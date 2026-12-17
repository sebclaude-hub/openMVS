/*
* SceneRefineCL.cl
*
* Copyright (c) 2014-2026 SEACAVE
*
* Author(s):
*
*      cDc <cdc.seacave@gmail.com>
*
*
* This program is free software: you can redistribute it and/or modify
* it under the terms of the GNU Affero General Public License as published by
* the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* This program is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
* GNU Affero General Public License for more details.
*
* You should have received a copy of the GNU Affero General Public License
* along with this program.  If not, see <http://www.gnu.org/licenses/>.
*
*
* Additional Terms:
*
*      You are required to preserve legal notices and author attributions in
*      that material or in the Appropriate Legal Notices displayed by works
*      containing it.
*/


// OpenCL C 1.2 kernels of the OpenCL mesh refinement (SceneRefineCL.cpp), embedded into the library at
// configure time (SceneRefineCL_cl.h) and compiled at runtime by the driver: a port of SceneRefineCUDA.cu
// (docs/design/MeshRefinement.md) for pinhole cameras, the algorithm unchanged.
//
// The vertices are packed float triples and the faces packed uint triples (Mesh::Vertex, Mesh::Face), read
// with vload3. Nothing is contracted into fused multiply-adds, and the divisions and square roots that CUDA
// rounds correctly (its defaults) are correctly rounded here too (div_cr, sqrt_cr): the device reports no
// correctly rounded single precision division.
//
// The kernels in the order of one evaluation: the rasterization of the mesh into the views
// (VertexOutcodes, ListFaceCandidates, ProjectMeshDepth/Face/Owners), per reference view its owner list (CountOwners, ScanViewCounts,
// CompactOwners, Count/Scan/ScatterOwnerTiles), the reference view's depth map and pixel rays (FaceDepth, PixelRays), per pair-direction the
// warp of image B into A (ImageMeshWarp) and the window statistics with the per-pixel photometric term
// (ComputeWindowStats), per reference view the atomic-free accumulation over its faces (AccumulateFacePhoto),
// and once per evaluation the reduction of the reliability sums (ReduceBlockSums) and the per-vertex gather
// (GatherVertexPhoto); the face normals, the Laplacian and bi-Laplacian, and the per-face areas of the
// preparation (FaceHistogram, ReduceFaceAreasPair). Where CUDA uses 64-bit atomics or warp primitives this port uses 32-bit atomics and
// local memory, with the same results (see each kernel).
//
// Build options set by the host (SceneRefineCL.cpp, from SceneRefineCommon.h, so the constants cannot drift):
//   BORDER, HALF_SIZE (Refine::Border, Refine::HalfSize), MIN_WINDOW_COUNT, VAR_FLOOR, RELIABILITY_VAR_OFFSET
// Optional:
//   -DHW_FILTER=1 (default) image B sampled with the hardware bilinear filter like CUDA's tex2D; -DHW_FILTER=0 the
//                 software bilinear interpolation (the checks against the CPU, ENTWURF 10.14 Nr. 3)
// Build options (negative tests only, never in production):
//   -DGEGENPROBE_RASTER=1 ProjectMeshFace takes the largest face id instead of the smallest
//   -DGEGENPROBE_REFINE=1 ComputeWindowStats flips the sign of the per-pixel photometric term
//   -DGEGENPROBE_FACELIST=1 ListFaceCandidates leaves every 997th candidate face out of the list of the three passes
//   -DGEGENPROBE_BIGFACE=1 the group kernels of the big faces (ProjectMesh*Big, AccumulateFacePhotoBig) do nothing
//   -DGEGENPROBE_OUTCODE=1 VertexOutcodes moves the right bound of the view 8 pixels inwards (rejects faces it must keep)

#pragma OPENCL FP_CONTRACT OFF

#define NO_ID 0xFFFFFFFFu

#if !defined(BORDER) || !defined(HALF_SIZE) || !defined(MIN_WINDOW_COUNT) || !defined(VAR_FLOOR) || !defined(RELIABILITY_VAR_OFFSET)
#error "BORDER, HALF_SIZE, MIN_WINDOW_COUNT, VAR_FLOOR and RELIABILITY_VAR_OFFSET have to be defined by the host"
#endif
#ifndef HW_FILTER
#define HW_FILTER 1
#endif
#ifndef GEGENPROBE_REFINE
#define GEGENPROBE_REFINE 0
#endif
#ifndef GEGENPROBE_FACELIST
#define GEGENPROBE_FACELIST 0
#endif
#ifndef GEGENPROBE_OUTCODE
#define GEGENPROBE_OUTCODE 0
#endif
#define WINDOW_AREA ((2*HALF_SIZE+1)*(2*HALF_SIZE+1))

// a pinhole view at the current scale (ClCamera of SceneRefineCL.cpp, passed by value): the intrinsics in
// pixels, the rotation world -> camera (row-major) and the centre, the size of the view in pixels
typedef struct {
	float fx, fy, cx, cy;
	float R[9];
	float C[3];
	int width, height;
} Camera;

// a/b correctly rounded (one Newton step on the residual, exact with fma)
inline float div_cr(const float a, const float b)
{
	const float q = a / b;
	const float r = fma(-q, b, a);
	return fma(r, 1.f / b, q);
}

// sqrt(x) correctly rounded
inline float sqrt_cr(const float x)
{
	const float s = sqrt(x);
	const float r = fma(-s, s, x);
	return fma(r, 0.5f / s, s);
}

inline float3 Div3(const float3 v, const float s)
{
	return (float3)(div_cr(v.x, s), div_cr(v.y, s), div_cr(v.z, s));
}

inline float Dot3(const float3 a, const float3 b)
{
	return (a.x*b.x + a.y*b.y) + a.z*b.z;
}

// R*v and R^T*v of a view's rotation (CUDA's Eigen products: the terms of a row in order)
inline float3 RotateW2C(const Camera* cam, const float3 v)
{
	return (float3)((cam->R[0]*v.x + cam->R[1]*v.y) + cam->R[2]*v.z,
		(cam->R[3]*v.x + cam->R[4]*v.y) + cam->R[5]*v.z,
		(cam->R[6]*v.x + cam->R[7]*v.y) + cam->R[8]*v.z);
}
inline float3 RotateC2W(const Camera* cam, const float3 v)
{
	return (float3)((cam->R[0]*v.x + cam->R[3]*v.y) + cam->R[6]*v.z,
		(cam->R[1]*v.x + cam->R[4]*v.y) + cam->R[7]*v.z,
		(cam->R[2]*v.x + cam->R[5]*v.y) + cam->R[8]*v.z);
}
// Pose::TransformPointW2C/C2W
inline float3 TransformW2C(const Camera* cam, const float3 X)
{
	return RotateW2C(cam, X - (float3)(cam->C[0], cam->C[1], cam->C[2]));
}
inline float3 TransformC2W(const Camera* cam, const float3 X)
{
	return RotateC2W(cam, X) + (float3)(cam->C[0], cam->C[1], cam->C[2]);
}
// Pinhole::Ray: the camera-space ray of pixel (x,y) at depth 1
inline float3 PixelRay(const Camera* cam, const float x, const float y)
{
	return (float3)(div_cr(x - cam->cx, cam->fx), div_cr(y - cam->cy, cam->fy), 1.f);
}
// Pinhole::Project of a camera-space point (true iff in front of the camera; the pixel is computed anyway)
inline bool ProjectPoint(const Camera* cam, const float3 Xc, float2* x)
{
	const float invZ = div_cr(1.f, Xc.z);
	*x = (float2)(cam->fx*(Xc.x*invZ) + cam->cx, cam->fy*(Xc.y*invZ) + cam->cy);
	return Xc.z > 0.f;
}


// R A S T E R I Z A T I O N ///////////////////////////////////////

// SEACAVE::EdgeFunction (Util.inl): (x2-x0) x (x1-x0), the same subtractions and products in the same order
inline float EdgeFunction(const float2 x0, const float2 x1, const float2 x2)
{
	const float ax = x2.x - x0.x, ay = x2.y - x0.y;
	const float bx = x1.x - x0.x, by = x1.y - x0.y;
	return ax*by - ay*bx;
}

// a face projected into a view (ProjectedFace of SceneRefineCUDA.cu), kept iff every vertex is in front of
// the camera and EdgeFunction(p0,p1,p2) > 0 (front-facing in y-down pixel coordinates), the CPU's
// RasterMesh::ProjectVertex and TImage::RasterizeTriangleBary(CULL=true); a face straddling the near plane is
// dropped, not clipped
typedef struct {
	float z0, z1, z2; // camera-space depths of the vertices
	float2 p0, p1, p2; // image-space vertices
	float invArea; // 1 / EdgeFunction(p0,p1,p2)
} ProjectedFace;

// Pinhole::Project of the camera-space point R*(X-C) in float (CUDA's projectVertex; the CPU projects in
// double and casts: the face maps agree up to the pixels on the faces' edges)
inline bool ProjectVertex(const Camera* cam, const float3 X, float2* pti, float* z)
{
	const float dx = X.x - cam->C[0], dy = X.y - cam->C[1], dz = X.z - cam->C[2];
	const float xc = (cam->R[0]*dx + cam->R[1]*dy) + cam->R[2]*dz;
	const float yc = (cam->R[3]*dx + cam->R[4]*dy) + cam->R[5]*dz;
	const float zc = (cam->R[6]*dx + cam->R[7]*dy) + cam->R[8]*dz;
	if (!(zc > 0.f))
		return false;
	const float invZ = div_cr(1.f, zc);
	*pti = (float2)(cam->fx*(xc*invZ) + cam->cx, cam->fy*(yc*invZ) + cam->cy);
	*z = zc;
	return true;
}

inline bool ProjectFace(__global const float* restrict vertices, const uint3 face, const Camera* cam, ProjectedFace* pf)
{
	if (!ProjectVertex(cam, vload3(face.x, vertices), &pf->p0, &pf->z0) ||
		!ProjectVertex(cam, vload3(face.y, vertices), &pf->p1, &pf->z1) ||
		!ProjectVertex(cam, vload3(face.z, vertices), &pf->p2, &pf->z2))
		return false;
	const float area = EdgeFunction(pf->p0, pf->p1, pf->p2);
	// also drops a face whose projection is not finite (CUDA keeps a NaN area)
	if (!(area > 0.f))
		return false;
	pf->invArea = div_cr(1.f, area);
	return true;
}

// perspective-correct barycentrics and depth of pixel (ix,iy) in a projected face, false if the pixel centre
// is outside it: TImage::RasterizeTriangleBary's inclusion test, SEACAVE::PerspectiveCorrectBarycentricCoordinates
// and RasterMesh::ComputeDepth expression for expression (CUDA's pixelBary), so that the three rasterizer passes
// and every later kernel compute the identical depth for the same pixel and face
inline bool PixelBary(const int ix, const int iy, const ProjectedFace* pf, float* nb0, float* nb1, float* nb2, float* depth)
{
	const float2 p = (float2)((float)ix, (float)iy);
	const float b0 = EdgeFunction(pf->p1, pf->p2, p) * pf->invArea;
	if (b0 < 0.f)
		return false;
	const float b1 = EdgeFunction(pf->p2, pf->p0, p) * pf->invArea;
	if (b1 < 0.f)
		return false;
	const float b2 = EdgeFunction(pf->p0, pf->p1, p) * pf->invArea;
	if (b2 < 0.f)
		return false;
	const float z0 = pf->z0, z1 = pf->z1, z2 = pf->z2;
	const float pb0 = (b0*z1)*z2;
	const float pb1 = (b1*z0)*z2;
	const float pb2 = (b2*z0)*z1;
	const float sum = (pb0 + pb1) + pb2;
	*nb0 = div_cr(pb0, sum); *nb1 = div_cr(pb1, sum); *nb2 = div_cr(pb2, sum);
	*depth = ((*nb0)*z0 + (*nb1)*z1) + (*nb2)*z2;
	return true;
}

// the projected face's bounding box padded by 0.5 px and clamped to [BORDER, size-BORDER-1], the pixel range
// the CPU's RasterMesh::Raster accepts (CUDA's faceBBox; the conversions saturate like CUDA's); false if empty
inline bool FaceBBox(const ProjectedFace* pf, const Camera* cam, int* ixMin, int* ixMax, int* iyMin, int* iyMax)
{
	*ixMin = max(convert_int_sat_rtp(fmin(fmin(pf->p0.x, pf->p1.x), pf->p2.x) - 0.5f), BORDER);
	*ixMax = min(convert_int_sat_rtn(fmax(fmax(pf->p0.x, pf->p1.x), pf->p2.x) + 0.5f), cam->width - BORDER - 1);
	*iyMin = max(convert_int_sat_rtp(fmin(fmin(pf->p0.y, pf->p1.y), pf->p2.y) - 0.5f), BORDER);
	*iyMax = min(convert_int_sat_rtn(fmax(fmax(pf->p0.y, pf->p1.y), pf->p2.y) + 0.5f), cam->height - BORDER - 1);
	return *ixMin <= *ixMax && *iyMin <= *iyMax;
}

// the pixels of row iy that PixelBary can accept, [*xa,*xb] within [ixMin,ixMax]; false if none. Along a row each of
// PixelBary's three edge tests is monotone in ix (EdgeFunction's ax = ix - x0 grows with ix, its products and
// difference round monotonically, invArea > 0), so every test passes on a prefix or a suffix of the row and all
// three on one interval; each end is found with the very expression PixelBary evaluates, from an estimate and
// stepping until the test flips, so the interval holds exactly the pixels that pass the three tests: the loops over
// it visit the same accepted pixels in the same order as the loops over the bounding box (bit for bit the same
// results), without the box's empty corners, which are most of the box of a long thin face
inline bool EdgeAccepts(const float2 a, const float2 b, const int ix, const int iy, const float invArea)
{
	const float2 p = (float2)((float)ix, (float)iy);
	return !(EdgeFunction(a, b, p) * invArea < 0.f);
}
inline void EdgeSpan(const float2 a, const float2 b, const int iy, const float invArea, int* xa, int* xb)
{
	const float by = b.y - a.y; // the sign of d EdgeFunction(a,b,(ix,iy)) / d ix
	if (*xa > *xb)
		return;
	if (!(by > 0.f) && !(by < 0.f)) {
		// a horizontal edge: the test is the same along the row (also the fallback for a non-finite slope)
		if (by == 0.f) {
			if (!EdgeAccepts(a, b, *xa, iy, invArea))
				*xb = *xa - 1;
		}
		return;
	}
	// estimated crossing of the edge with the row, clamped into the interval
	const float xc = a.x + div_cr(((float)iy - a.y) * (b.x - a.x), by);
	int x = clamp(convert_int_sat_rte(xc), *xa, *xb);
	if (by > 0.f) {
		// passes on a suffix: the first passing pixel
		if (EdgeAccepts(a, b, x, iy, invArea)) {
			while (x > *xa && EdgeAccepts(a, b, x - 1, iy, invArea))
				--x;
		} else {
			do ++x; while (x <= *xb && !EdgeAccepts(a, b, x, iy, invArea));
		}
		*xa = x;
	} else {
		// passes on a prefix: the last passing pixel
		if (EdgeAccepts(a, b, x, iy, invArea)) {
			while (x < *xb && EdgeAccepts(a, b, x + 1, iy, invArea))
				++x;
		} else {
			do --x; while (x >= *xa && !EdgeAccepts(a, b, x, iy, invArea));
		}
		*xb = x;
	}
}
inline bool RowSpan(const ProjectedFace* pf, const int iy, const int ixMin, const int ixMax, int* xa, int* xb)
{
	*xa = ixMin; *xb = ixMax;
	// the argument needs finite edge tests that cannot overflow (coordinates below 2^24): else the whole row of
	// the box, as before
	const float extent = fmax(fmax(fmax(fabs(pf->p0.x), fabs(pf->p0.y)), fmax(fabs(pf->p1.x), fabs(pf->p1.y))), fmax(fabs(pf->p2.x), fabs(pf->p2.y)));
	if (!(extent < 16777216.f) || !isfinite(pf->invArea))
		return true;
	// PixelBary's tests in its order: b0 on edge (p1,p2), b1 on (p2,p0), b2 on (p0,p1)
	EdgeSpan(pf->p1, pf->p2, iy, pf->invArea, xa, xb);
	EdgeSpan(pf->p2, pf->p0, iy, pf->invArea, xa, xb);
	EdgeSpan(pf->p0, pf->p1, iy, pf->invArea, xa, xb);
	return *xa <= *xb;
}

// The rasterizer: one work-item per face (its pixels row by row, RowSpan), the whole mesh into one view, in
// three passes over the same arithmetic (CUDA does two with a 64-bit atomicMin of (depth bits << 32 | face id),
// which this device does not have). Pass 1 (ProjectMeshDepth) atomic_min's the depth bits into every covered pixel (the depth is
// positive, so its bits order like the float; the host presets 0xFFFFFFFF), pass 2 (ProjectMeshFace)
// atomic_min's the face id into the pixels whose minimum is the face's own depth (the host presets the face
// map to NO_ID): together exactly the lexicographic minimum (depth, id) of CUDA's key, the same face map.
// Pass 3 (ProjectMeshOwners, only where the owner bits are wanted) sets the face's bit in the view's owner
// words iff it won at least one pixel (CUDA's ballot): one atomic_or per face, into words the host zeroed.
// Only about a fifth of the faces survive ProjectFace and FaceBBox in a view, scattered over the face ids so
// that nearly every wave holds some; the projection alone was about half of the rasterizer's time, and of it
// mostly the three random reads of the face's vertices, not the arithmetic. So before the passes each vertex is
// projected once per view and classified by an outcode (VertexOutcodes, one byte per vertex), and
// ListFaceCandidates lists the faces whose outcodes do not prove that ProjectFace or FaceBBox fails (faceList,
// its length in *listCount, which the host zeroed); the three passes loop over that list with a fixed grid
// instead of over all faces, and each still applies ProjectFace and FaceBBox itself. The rejection is exact
// (see VertexOutcode), so the passes see every face they would keep; every write of the passes is an atomic
// min/or, so neither the list's order (it depends on the scheduling) nor the grid changes the face map or the
// owner bits. Should the list overflow (*listCount > listCapacity) the passes loop over all faces as before
// (same result).
// A work-item's time grows with the pixels of its face, and a few faces of very many pixels (a coarse scale seen
// from close by, or a degenerate mesh) would make one launch, and so one GPU job, last for seconds and trip the
// watchdog. So a face whose box holds more than BIG_FACE_AREA pixels is left to a second kernel per pass
// (ProjectMesh*Big): pass 1 lists it (bigList, its length in *bigCount, which the host zeroed), and each of the
// three Big kernels gives every listed face to one work-group whose work-items take its rows in turn. The pixels
// and the tests are the same, the writes atomic min/or, so the face map and the owner bits are the same. Should
// the list overflow, pass 1 rasterizes the faces past its capacity itself, and passes 2 and 3 do every big face
// themselves (*bigCount > bigCapacity), the Big kernels of these passes nothing.

#define RASTER_GROUP 64 // the work-group size of ListFaceCandidates and the Big kernels (MeshRefineCL::Launch)
#define BIG_FACE_AREA 1024 // the most pixels of a face's box that one work-item rasterizes or accumulates alone

// whether the face's box (FaceBBox) is too large for one work-item (the product fits: the box is within a view)
inline bool BigFace(const int ixMin, const int ixMax, const int iyMin, const int iyMax)
{
	return (ixMax - ixMin + 1) * (iyMax - iyMin + 1) > BIG_FACE_AREA;
}

// a big face into the list of the Big kernels; false if the list is full (then the caller does the face itself)
inline bool ListBigFace(__global uint* restrict bigList, __global uint* restrict bigCount, const uint bigCapacity, const uint f)
{
	const uint slot = atomic_inc(bigCount);
	if (slot >= bigCapacity)
		return false;
	bigList[slot] = f;
	return true;
}

// the outcode of a vertex in a view: OC_BEHIND if ProjectVertex fails (then ProjectFace fails for every face of
// the vertex), else OC_LEFT/RIGHT/TOP/BOTTOM where this vertex's own coordinate already puts FaceBBox's bound
// past the opposite end of the view's range: FaceBBox's bounds round fmin/fmax of the three coordinates, and
// fmin/fmax return one of them bit for bit (finite), so when all three vertices of a face carry the same side
// bit, the bound computed from them is past the range and FaceBBox fails. ProjectVertex is the very function
// ProjectFace calls (same program, no contraction), so the coordinates are the same numbers. A non-finite
// coordinate claims no side (0): fmin/fmax would skip a NaN, and such a face is kept for the full test.
#define OC_LEFT 1u
#define OC_RIGHT 2u
#define OC_TOP 4u
#define OC_BOTTOM 8u
#define OC_BEHIND 128u
inline uint VertexOutcode(const Camera* cam, const float3 X)
{
	float2 p;
	float z;
	if (!ProjectVertex(cam, X, &p, &z))
		return OC_BEHIND;
	if (!isfinite(p.x) || !isfinite(p.y))
		return 0u;
	#if GEGENPROBE_OUTCODE
	const int xLast = cam->width - BORDER - 9; // counter-check: rejects faces within the last 8 columns
	#else
	const int xLast = cam->width - BORDER - 1;
	#endif
	uint code = 0u;
	if (convert_int_sat_rtn(p.x + 0.5f) < BORDER) // FaceBBox's ixMax below its ixMin floor
		code |= OC_LEFT;
	if (convert_int_sat_rtp(p.x - 0.5f) > xLast) // ixMin above ixMax's ceiling
		code |= OC_RIGHT;
	if (convert_int_sat_rtn(p.y + 0.5f) < BORDER)
		code |= OC_TOP;
	if (convert_int_sat_rtp(p.y - 0.5f) > cam->height - BORDER - 1)
		code |= OC_BOTTOM;
	return code;
}

__kernel void VertexOutcodes(
	__global const float* restrict vertices,
	__global uchar* restrict outcodes,
	const Camera cam,
	const uint numVertices)
{
	const uint v = get_global_id(0);
	if (v < numVertices)
		outcodes[v] = (uchar)VertexOutcode(&cam, vload3(v, vertices));
}

// the faces whose outcodes leave ProjectFace and FaceBBox open into the list (a slot each in local memory, then
// one global atomic per group for their place), in list order: if ordered, orderedFaces holds the faces in a
// spatial order and faceOrder their ids (MeshRefineCL's SpatialFaceOrder), so that a wave of the passes reads the
// vertices of neighboring faces; else orderedFaces holds the faces in id order (faceOrder unread)
__kernel __attribute__((reqd_work_group_size(RASTER_GROUP, 1, 1)))
void ListFaceCandidates(
	__global const uint* restrict orderedFaces,
	__global const uint* restrict faceOrder,
	const uint ordered,
	__global const uchar* restrict outcodes,
	__global uint* restrict faceList,
	__global uint* restrict listCount,
	const uint listCapacity,
	const uint numFaces)
{
	__local uint groupCount, groupBase;
	const uint i = get_global_id(0), lid = get_local_id(0);
	const uint f = i < numFaces && ordered ? faceOrder[i] : i;
	if (lid == 0)
		groupCount = 0;
	barrier(CLK_LOCAL_MEM_FENCE);
	bool bCand = false;
	#if GEGENPROBE_FACELIST
	if (i < numFaces && f % 997 != 0) { // counter-check of the list: some candidate faces are missing from the passes
	#else
	if (i < numFaces) {
	#endif
		const uint3 face = vload3(i, orderedFaces);
		const uint c0 = outcodes[face.x], c1 = outcodes[face.y], c2 = outcodes[face.z];
		bCand = ((c0 | c1 | c2) & OC_BEHIND) == 0u && (c0 & c1 & c2) == 0u;
	}
	uint slot = 0;
	if (bCand)
		slot = atomic_inc(&groupCount);
	barrier(CLK_LOCAL_MEM_FENCE);
	if (lid == 0)
		groupBase = groupCount > 0 ? atomic_add(listCount, groupCount) : 0;
	barrier(CLK_LOCAL_MEM_FENCE);
	if (bCand && groupBase + slot < listCapacity)
		faceList[groupBase + slot] = f;
}

// the depth bits of the face's pixels into depthBits (pass 1), rows iyFirst, iyFirst+iyStep, ... of its box
inline void RasterDepth(const ProjectedFace* pf, const int ixMin, const int ixMax, const int iyFirst, const int iyMax, const int iyStep,
	__global uint* restrict depthBits, const int width)
{
	for (int iy = iyFirst; iy <= iyMax; iy += iyStep) {
		int xa, xb;
		if (!RowSpan(pf, iy, ixMin, ixMax, &xa, &xb))
			continue;
		for (int ix = xa; ix <= xb; ++ix) {
			float nb0, nb1, nb2, depth;
			if (PixelBary(ix, iy, pf, &nb0, &nb1, &nb2, &depth))
				atomic_min(&depthBits[iy*width + ix], as_uint(depth));
		}
	}
}

// the face of list position i (the three passes): the list if it holds every candidate face, else every face
inline uint ListedFace(__global const uint* restrict faceList, const bool bList, const uint i)
{
	return bList ? faceList[i] : i;
}

// the face id into the face's pixels whose minimum depth is its own (pass 2), rows iyFirst, iyFirst+iyStep, ...
inline void RasterFace(const ProjectedFace* pf, const int ixMin, const int ixMax, const int iyFirst, const int iyMax, const int iyStep,
	__global const uint* restrict depthBits, __global uint* restrict faceMap, const int width, const uint f)
{
	for (int iy = iyFirst; iy <= iyMax; iy += iyStep) {
		int xa, xb;
		if (!RowSpan(pf, iy, ixMin, ixMax, &xa, &xb))
			continue;
		for (int ix = xa; ix <= xb; ++ix) {
			float nb0, nb1, nb2, depth;
			if (!PixelBary(ix, iy, pf, &nb0, &nb1, &nb2, &depth))
				continue;
			const int pixIdx = iy*width + ix;
			if (depthBits[pixIdx] == as_uint(depth)) {
				#if GEGENPROBE_RASTER
				atomic_max(&faceMap[pixIdx], f); // counter-check of the rasterization test: never replaces NO_ID
				#else
				atomic_min(&faceMap[pixIdx], f);
				#endif
			}
		}
	}
}

// whether the face won at least one pixel of the face map (pass 3), rows iyFirst, iyFirst+iyStep, ...
inline bool FaceOwnsPixel(const ProjectedFace* pf, const int ixMin, const int ixMax, const int iyFirst, const int iyMax, const int iyStep,
	__global const uint* restrict faceMap, const int width, const uint f)
{
	for (int iy = iyFirst; iy <= iyMax; iy += iyStep) {
		int xa, xb;
		if (!RowSpan(pf, iy, ixMin, ixMax, &xa, &xb))
			continue;
		for (int ix = xa; ix <= xb; ++ix) {
			float nb0, nb1, nb2, depth;
			if (PixelBary(ix, iy, pf, &nb0, &nb1, &nb2, &depth) && faceMap[iy*width + ix] == f)
				return true;
		}
	}
	return false;
}

__kernel void ProjectMeshDepth(
	__global const float* restrict vertices,
	__global const uint* restrict faces,
	__global uint* restrict depthBits,
	__global const uint* restrict faceList,
	__global const uint* restrict listCount,
	const uint listCapacity,
	__global uint* restrict bigList,
	__global uint* restrict bigCount,
	const uint bigCapacity,
	const Camera cam,
	const uint numFaces)
{
	const uint count = *listCount;
	const bool bList = count <= listCapacity;
	const uint n = bList ? count : numFaces;
	for (uint i = get_global_id(0); i < n; i += get_global_size(0)) {
		const uint f = ListedFace(faceList, bList, i);
		ProjectedFace pf;
		int ixMin, ixMax, iyMin, iyMax;
		if (!ProjectFace(vertices, vload3(f, faces), &cam, &pf) || !FaceBBox(&pf, &cam, &ixMin, &ixMax, &iyMin, &iyMax))
			continue;
		if (BigFace(ixMin, ixMax, iyMin, iyMax) && ListBigFace(bigList, bigCount, bigCapacity, f))
			continue; // ProjectMeshDepthBig
		RasterDepth(&pf, ixMin, ixMax, iyMin, iyMax, 1, depthBits, cam.width);
	}
}

__kernel void ProjectMeshFace(
	__global const float* restrict vertices,
	__global const uint* restrict faces,
	__global const uint* restrict depthBits,
	__global uint* restrict faceMap,
	__global const uint* restrict faceList,
	__global const uint* restrict listCount,
	const uint listCapacity,
	__global const uint* restrict bigCount,
	const uint bigCapacity,
	const Camera cam,
	const uint numFaces)
{
	const uint count = *listCount;
	const bool bList = count <= listCapacity;
	const uint n = bList ? count : numFaces;
	const bool bBigListed = *bigCount <= bigCapacity; // else this pass does the big faces too
	for (uint i = get_global_id(0); i < n; i += get_global_size(0)) {
		const uint f = ListedFace(faceList, bList, i);
		ProjectedFace pf;
		int ixMin, ixMax, iyMin, iyMax;
		if (!ProjectFace(vertices, vload3(f, faces), &cam, &pf) || !FaceBBox(&pf, &cam, &ixMin, &ixMax, &iyMin, &iyMax))
			continue;
		if (bBigListed && BigFace(ixMin, ixMax, iyMin, iyMax))
			continue; // ProjectMeshFaceBig
		RasterFace(&pf, ixMin, ixMax, iyMin, iyMax, 1, depthBits, faceMap, cam.width, f);
	}
}

__kernel void ProjectMeshOwners(
	__global const float* restrict vertices,
	__global const uint* restrict faces,
	__global const uint* restrict faceMap,
	__global uint* restrict ownerBits,
	const uint ownerOffset,
	__global const uint* restrict faceList,
	__global const uint* restrict listCount,
	const uint listCapacity,
	__global const uint* restrict bigCount,
	const uint bigCapacity,
	const Camera cam,
	const uint numFaces)
{
	ownerBits += ownerOffset; // the words of this view
	const uint count = *listCount;
	const bool bList = count <= listCapacity;
	const uint n = bList ? count : numFaces;
	const bool bBigListed = *bigCount <= bigCapacity; // else this pass does the big faces too
	for (uint i = get_global_id(0); i < n; i += get_global_size(0)) {
		const uint f = ListedFace(faceList, bList, i);
		ProjectedFace pf;
		int ixMin, ixMax, iyMin, iyMax;
		if (!ProjectFace(vertices, vload3(f, faces), &cam, &pf) || !FaceBBox(&pf, &cam, &ixMin, &ixMax, &iyMin, &iyMax))
			continue;
		if (bBigListed && BigFace(ixMin, ixMax, iyMin, iyMax))
			continue; // ProjectMeshOwnersBig
		if (FaceOwnsPixel(&pf, ixMin, ixMax, iyMin, iyMax, 1, faceMap, cam.width, f))
			atomic_or(&ownerBits[f >> 5], 1u << (f & 31));
	}
}

// the big faces of the passes: work-group g takes list entries g, g+groups, ..., its work-item l the rows
// iyMin+l, iyMin+l+RASTER_GROUP, ... of the face's box; how many entries pass 1 listed (all of them unless the
// list overflowed, see above). The face passed ProjectFace and FaceBBox in pass 1, the same tests here
inline uint BigListed(__global const uint* restrict bigCount, const uint bigCapacity, const bool bOverflowToo)
{
	#if GEGENPROBE_BIGFACE
	return 0u; // counter-check: the big faces are not rasterized (nor accumulated)
	#else
	const uint count = *bigCount;
	return count <= bigCapacity ? count : (bOverflowToo ? bigCapacity : 0u);
	#endif
}

__kernel __attribute__((reqd_work_group_size(RASTER_GROUP, 1, 1)))
void ProjectMeshDepthBig(
	__global const float* restrict vertices,
	__global const uint* restrict faces,
	__global uint* restrict depthBits,
	__global const uint* restrict bigList,
	__global const uint* restrict bigCount,
	const uint bigCapacity,
	const Camera cam)
{
	const uint n = BigListed(bigCount, bigCapacity, true);
	for (uint i = get_group_id(0); i < n; i += get_num_groups(0)) {
		ProjectedFace pf;
		int ixMin, ixMax, iyMin, iyMax;
		if (ProjectFace(vertices, vload3(bigList[i], faces), &cam, &pf) && FaceBBox(&pf, &cam, &ixMin, &ixMax, &iyMin, &iyMax))
			RasterDepth(&pf, ixMin, ixMax, iyMin + (int)get_local_id(0), iyMax, RASTER_GROUP, depthBits, cam.width);
	}
}

__kernel __attribute__((reqd_work_group_size(RASTER_GROUP, 1, 1)))
void ProjectMeshFaceBig(
	__global const float* restrict vertices,
	__global const uint* restrict faces,
	__global const uint* restrict depthBits,
	__global uint* restrict faceMap,
	__global const uint* restrict bigList,
	__global const uint* restrict bigCount,
	const uint bigCapacity,
	const Camera cam)
{
	const uint n = BigListed(bigCount, bigCapacity, false);
	for (uint i = get_group_id(0); i < n; i += get_num_groups(0)) {
		const uint f = bigList[i];
		ProjectedFace pf;
		int ixMin, ixMax, iyMin, iyMax;
		if (ProjectFace(vertices, vload3(f, faces), &cam, &pf) && FaceBBox(&pf, &cam, &ixMin, &ixMax, &iyMin, &iyMax))
			RasterFace(&pf, ixMin, ixMax, iyMin + (int)get_local_id(0), iyMax, RASTER_GROUP, depthBits, faceMap, cam.width, f);
	}
}

__kernel __attribute__((reqd_work_group_size(RASTER_GROUP, 1, 1)))
void ProjectMeshOwnersBig(
	__global const float* restrict vertices,
	__global const uint* restrict faces,
	__global const uint* restrict faceMap,
	__global uint* restrict ownerBits,
	const uint ownerOffset,
	__global const uint* restrict bigList,
	__global const uint* restrict bigCount,
	const uint bigCapacity,
	const Camera cam)
{
	ownerBits += ownerOffset; // the words of this view
	const uint n = BigListed(bigCount, bigCapacity, false);
	for (uint i = get_group_id(0); i < n; i += get_num_groups(0)) {
		const uint f = bigList[i];
		ProjectedFace pf;
		int ixMin, ixMax, iyMin, iyMax;
		// every work-item that finds a pixel of the face sets the bit (the same bit, an atomic or)
		if (ProjectFace(vertices, vload3(f, faces), &cam, &pf) && FaceBBox(&pf, &cam, &ixMin, &ixMax, &iyMin, &iyMax) &&
			FaceOwnsPixel(&pf, ixMin, ixMax, iyMin + (int)get_local_id(0), iyMax, RASTER_GROUP, faceMap, cam.width, f))
			atomic_or(&ownerBits[f >> 5], 1u << (f & 31));
	}
}


// the depth the rasterizer gave pixel (ix,iy) of the face that won it (CUDA's pixelDepth): the same projection
// and PixelBary in the same program, so the identical number; 0 should the face not cover the pixel (it does
// whenever the face map names it there)
inline float PixelDepth(__global const float* restrict vertices, __global const uint* restrict faces,
	const uint idxFace, const Camera* cam, const int ix, const int iy)
{
	ProjectedFace pf;
	float nb0, nb1, nb2, depth;
	if (!ProjectFace(vertices, vload3(idxFace, faces), cam, &pf) || !PixelBary(ix, iy, &pf, &nb0, &nb1, &nb2, &depth))
		return 0.f;
	return depth;
}


// O W N E R   L I S T S ///////////////////////////////////////////

// The dense list of the faces whose owner bit is set in one reference view, built before the view's accumulation
// (CUDA's kernelCountOwners/ScanViewCounts/CompactOwners/SortOwnersTile, there once per evaluation over every view;
// here per view, as the views' face maps come and go through the host's face-map pool). The view's owner words
// are split into `parts` consecutive runs of partWords words, one work-group each, so that one view keeps every
// compute unit busy: CountOwners popcounts each run, ScanViewCounts (one work-item) prefix-sums the counts into
// the runs' offsets into the list (parts+1 entries, the last the list's length), CompactOwners writes each run's
// face ids in face order, and Count/Scan/ScatterOwnerTiles reorder the list by the image tile the face's box
// starts in, each part of the list in a work-group of its own (the tile computed twice, for the histogram and for
// the scatter, instead of kept in a third list-sized buffer). The accumulation then runs one work-item per face the
// view owns, reading the length from the offsets (no read-back). Neither the list order nor its place touch the
// result: a face folds its own pixels, in raster order, into its own slots. All integer, so the scans may run in
// any order (CUDA's warp shuffles become local memory).

#define GROUP_SIZE 256 // the work-group size of the owner-list kernels (set by the host as well)
#define MAX_TILE_BUCKETS 4096 // the most tiles of a view the host chooses (MeshRefineCL::UploadImages)

// exclusive prefix sum of one value per work-item over the work-group of GROUP_SIZE: the work-item's exclusive
// prefix, and the group total in *total; scratch is GROUP_SIZE words of local memory, free when this returns
inline uint GroupScanExclusive(const uint v, uint* total, __local uint* scratch)
{
	const uint lid = get_local_id(0);
	scratch[lid] = v;
	barrier(CLK_LOCAL_MEM_FENCE);
	for (uint d = 1; d < GROUP_SIZE; d <<= 1) {
		const uint t = lid >= d ? scratch[lid - d] : 0u;
		barrier(CLK_LOCAL_MEM_FENCE);
		scratch[lid] += t;
		barrier(CLK_LOCAL_MEM_FENCE);
	}
	const uint incl = scratch[lid];
	*total = scratch[GROUP_SIZE - 1];
	barrier(CLK_LOCAL_MEM_FENCE);
	return incl - v;
}

__kernel __attribute__((reqd_work_group_size(GROUP_SIZE, 1, 1)))
void CountOwners(
	__global const uint* restrict ownerBits, // numWords per view, view-major
	__global uint* restrict counts, // 1 per run
	const uint numWords, const uint view, const uint partWords)
{
	__local uint scratch[GROUP_SIZE];
	const uint first = get_group_id(0) * partWords, end = min(first + partWords, numWords);
	__global const uint* words = ownerBits + (size_t)view * numWords;
	uint n = 0;
	for (uint w = first + get_local_id(0); w < end; w += GROUP_SIZE)
		n += popcount(words[w]);
	uint total;
	GroupScanExclusive(n, &total, scratch);
	if (get_local_id(0) == 0)
		counts[get_group_id(0)] = total;
}

__kernel void ScanViewCounts(
	__global const uint* restrict counts,
	__global uint* restrict offsets, // numViews+1: the exclusive prefix sum of counts, then the total
	const uint numViews)
{
	if (get_global_id(0) != 0)
		return;
	uint running = 0;
	for (uint i = 0; i < numViews; ++i) {
		offsets[i] = running;
		running += counts[i];
	}
	offsets[numViews] = running;
}

__kernel __attribute__((reqd_work_group_size(GROUP_SIZE, 1, 1)))
void CompactOwners(
	__global const uint* restrict ownerBits,
	__global const uint* restrict offsets,
	__global uint* restrict ownerList, // offsets[parts] entries: the view's owner faces, in face order
	const uint numWords, const uint view, const uint partWords)
{
	__local uint scratch[GROUP_SIZE];
	const uint first = get_group_id(0) * partWords, end = min(first + partWords, numWords);
	__global const uint* words = ownerBits + (size_t)view * numWords;
	__global uint* list = ownerList + offsets[get_group_id(0)];
	uint running = 0;
	for (uint base = first; base < end; base += GROUP_SIZE) {
		const uint w = base + get_local_id(0);
		uint bits = w < end ? words[w] : 0u;
		uint total;
		uint pos = running + GroupScanExclusive(popcount(bits), &total, scratch);
		while (bits) {
			const uint lowest = bits & (0u - bits);
			list[pos++] = w*32u + (31u - clz(lowest));
			bits ^= lowest;
		}
		running += total;
	}
}

// the tile bucket of an owner face of a view: the tile its box starts in, row-major over tilesX tiles per row
inline uint OwnerTileKey(__global const float* restrict vertices, __global const uint* restrict faces, const Camera* cam,
	const uint idxFace, const int tileShiftX, const int tileShiftY, const int tilesX, const int numBuckets)
{
	ProjectedFace pf;
	int ixMin = 0, ixMax = -1, iyMin = 0, iyMax = -1;
	// it owns a pixel of this view, so the projection succeeds (tile 0 otherwise, harmless)
	if (!ProjectFace(vertices, vload3(idxFace, faces), cam, &pf) || !FaceBBox(&pf, cam, &ixMin, &ixMax, &iyMin, &iyMax))
		ixMin = iyMin = 0;
	return (uint)min((iyMin >> tileShiftY) * tilesX + (ixMin >> tileShiftX), numBuckets - 1);
}

// the part of the view's owner list (length in offsets[parts]) the work-group `chunk` of `chunks` sorts
inline void OwnerChunk(__global const uint* restrict offsets, const uint parts, const uint chunk, const uint chunks, uint* off, uint* n)
{
	const uint length = offsets[parts];
	*off = (uint)((ulong)length * chunk / chunks);
	*n = (uint)((ulong)length * (chunk + 1) / chunks) - *off;
}

// the sort by tile in three kernels, so that every compute unit takes a part of the list and the list still
// comes out in the order of the tiles over the whole view: CountOwnerTiles writes each part's tile histogram
// (chunks x MAX_TILE_BUCKETS counts), ScanOwnerTiles (one work-group) turns them into each part's first
// position per tile (tile-major, part-minor), ScatterOwnerTiles moves each face to its position
__kernel __attribute__((reqd_work_group_size(GROUP_SIZE, 1, 1)))
void CountOwnerTiles(
	__global const float* restrict vertices,
	__global const uint* restrict faces,
	__global const Camera* restrict cameras, // one per view
	__global const uint* restrict offsets, // the list's length in offsets[parts]
	__global const uint* restrict listIn,
	__global uint* restrict tileCounts, // MAX_TILE_BUCKETS per part
	const int tileShiftX, const int tileShiftY, const uint view, const uint parts)
{
	__local uint hist[MAX_TILE_BUCKETS];
	const uint chunk = get_group_id(0), lid = get_local_id(0);
	const Camera cam = cameras[view];
	uint off, n;
	OwnerChunk(offsets, parts, chunk, get_num_groups(0), &off, &n);
	const int tilesX = (cam.width + (1 << tileShiftX) - 1) >> tileShiftX;
	const int numBuckets = tilesX * ((cam.height + (1 << tileShiftY) - 1) >> tileShiftY);
	for (int b = lid; b < MAX_TILE_BUCKETS; b += GROUP_SIZE)
		hist[b] = 0;
	barrier(CLK_LOCAL_MEM_FENCE);
	for (uint i = lid; i < n; i += GROUP_SIZE)
		atomic_inc(&hist[OwnerTileKey(vertices, faces, &cam, listIn[off + i], tileShiftX, tileShiftY, tilesX, numBuckets)]);
	barrier(CLK_LOCAL_MEM_FENCE);
	for (int b = lid; b < MAX_TILE_BUCKETS; b += GROUP_SIZE)
		tileCounts[chunk*MAX_TILE_BUCKETS + b] = hist[b];
}

__kernel __attribute__((reqd_work_group_size(GROUP_SIZE, 1, 1)))
void ScanOwnerTiles(
	__global uint* restrict tileCounts, // in: the counts of every part, out: the part's first position per tile
	const uint chunks)
{
	__local uint scratch[GROUP_SIZE];
	// each work-item a run of consecutive tiles: their totals over the parts, the runs scanned, then the positions
	#define RUN (MAX_TILE_BUCKETS / GROUP_SIZE)
	const uint lid = get_local_id(0);
	uint run = 0;
	for (uint k = 0; k < RUN; ++k)
		for (uint c = 0; c < chunks; ++c)
			run += tileCounts[c*MAX_TILE_BUCKETS + lid*RUN + k];
	uint total;
	uint pos = GroupScanExclusive(run, &total, scratch);
	for (uint k = 0; k < RUN; ++k)
		for (uint c = 0; c < chunks; ++c) {
			const uint idx = c*MAX_TILE_BUCKETS + lid*RUN + k;
			const uint count = tileCounts[idx];
			tileCounts[idx] = pos;
			pos += count;
		}
	#undef RUN
}

__kernel __attribute__((reqd_work_group_size(GROUP_SIZE, 1, 1)))
void ScatterOwnerTiles(
	__global const float* restrict vertices,
	__global const uint* restrict faces,
	__global const Camera* restrict cameras, // one per view
	__global const uint* restrict offsets, // the list's length in offsets[parts]
	__global const uint* restrict listIn,
	__global uint* restrict listOut,
	__global const uint* restrict tileCounts, // the part's first position per tile (ScanOwnerTiles)
	const int tileShiftX, const int tileShiftY, const uint view, const uint parts)
{
	__local uint hist[MAX_TILE_BUCKETS];
	const uint chunk = get_group_id(0), lid = get_local_id(0);
	const Camera cam = cameras[view];
	uint off, n;
	OwnerChunk(offsets, parts, chunk, get_num_groups(0), &off, &n);
	const int tilesX = (cam.width + (1 << tileShiftX) - 1) >> tileShiftX;
	const int numBuckets = tilesX * ((cam.height + (1 << tileShiftY) - 1) >> tileShiftY);
	for (int b = lid; b < MAX_TILE_BUCKETS; b += GROUP_SIZE)
		hist[b] = tileCounts[chunk*MAX_TILE_BUCKETS + b];
	barrier(CLK_LOCAL_MEM_FENCE);
	for (uint i = lid; i < n; i += GROUP_SIZE) {
		const uint idxFace = listIn[off + i];
		const uint p = atomic_inc(&hist[OwnerTileKey(vertices, faces, &cam, idxFace, tileShiftX, tileShiftY, tilesX, numBuckets)]);
		listOut[p] = idxFace;
	}
}


// P H O T O M E T R I C   E V A L U A T I O N /////////////////////

// FaceDepth: one work-item per pixel, once per accumulation group: the reference view's depth map (0 where
// uncovered) recomputed from its face map, for its pair-directions' warps and window statistics
__kernel void FaceDepth(
	__global const float* restrict vertices,
	__global const uint* restrict faces,
	__global const uint* restrict faceMap,
	__global float* restrict depthMap,
	const Camera cam)
{
	const int x = get_global_id(0), y = get_global_id(1);
	if (x >= cam.width || y >= cam.height)
		return;
	const int pixIdx = y*cam.width + x;
	const uint idxFace = faceMap[pixIdx];
	depthMap[pixIdx] = idxFace == NO_ID ? 0.f : PixelDepth(vertices, faces, idxFace, &cam, x, y);
}

// PixelRays: one work-item per column and row of the reference view, once per accumulation group: PixelRay's
// two divisions depend on one coordinate each, so the ray of pixel (x,y) is (rays[x], rays[width+y], 1), the very
// numbers PixelRay computes, for the warps and the photometric terms of the view's pair-directions
__kernel void PixelRays(
	__global float* restrict rays,
	const Camera cam)
{
	const int i = get_global_id(0);
	if (i < cam.width)
		rays[i] = div_cr((float)i - cam.cx, cam.fx);
	else if (i < cam.width + cam.height)
		rays[i] = div_cr((float)(i - cam.width) - cam.cy, cam.fy);
}
inline float3 TableRay(__global const float* restrict rays, const int width, const int x, const int y)
{
	return (float3)(rays[x], rays[width + y], 1.f);
}

// the images are sampled with texel centres at integer+0.5 (CUDA's tex2D with non-normalised coordinates), the
// CPU's TImage::sample at integers: the callers add 0.5. A view's image fills the top-left corner of its slot
// (SceneRefineCL.cpp, ImageSlot), the camera has its size; every sample lies at least BORDER-0.5 pixels inside
// the view (ImageMeshWarp's border rule), so the clamp never reaches the slot's edge
#if HW_FILTER
__constant sampler_t linearSampler = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
#define SAMPLE(img, cam, sx, sy) read_imagef(img, linearSampler, (float2)((sx), (sy))).x
#else
// bilinear interpolation in software, the texel indices clamped to the view like the hardware's
// CLK_ADDRESS_CLAMP_TO_EDGE (PatchMatchCL.cl's Bilinear)
inline float Bilinear(__read_only image2d_t img, const int w, const int h, const float x, const float y)
{
	float xb = x - 0.5f, yb = y - 0.5f;
	xb = xb > -1.f ? (xb < (float)w ? xb : (float)w) : -1.f;
	yb = yb > -1.f ? (yb < (float)h ? yb : (float)h) : -1.f;
	const float x0f = floor(xb), y0f = floor(yb);
	const float a = xb - x0f, b = yb - y0f;
	const int x0 = (int)x0f, y0 = (int)y0f;
	const int i0 = clamp(x0, 0, w - 1), i1 = clamp(x0 + 1, 0, w - 1);
	const int j0 = clamp(y0, 0, h - 1), j1 = clamp(y0 + 1, 0, h - 1);
	const float t00 = read_imagef(img, (int2)(i0, j0)).x, t10 = read_imagef(img, (int2)(i1, j0)).x;
	const float t01 = read_imagef(img, (int2)(i0, j1)).x, t11 = read_imagef(img, (int2)(i1, j1)).x;
	const float top = (1.f - a) * t00 + a * t10;
	const float bottom = (1.f - a) * t01 + a * t11;
	return (1.f - b) * top + b * bottom;
}
#define SAMPLE(img, cam, sx, sy) Bilinear(img, (cam)->width, (cam)->height, (sx), (sy))
#endif

// ImageMeshWarp: one work-item per pixel of A, image B warped into A through the mesh, and the mask of the
// pixels that made it (the CPU's MeshRefine::ImageMeshWarp, CUDA's kernelImageMeshWarp). A rejected pixel stays 0
// like the CPU's zero-filled imageAB: ComputeWindowStats masks it out of every window sum
__kernel void ImageMeshWarp(
	__global const float* restrict vertices,
	__global const uint* restrict faces,
	__global const float* restrict depthMapA,
	__global const float* restrict raysA, // PixelRays of view A
	__global const uint* restrict faceMapB,
	__global const uchar* restrict keepA, // per-pixel keep-mask of image A, only read if hasKeepA
	__global const uchar* restrict keepB, // per-pixel keep-mask of image B, only read if hasKeepB
	const int hasKeepA, const int hasKeepB,
	__global uchar* restrict mask,
	__global float* restrict imageAB,
	const Camera camA,
	const Camera camB,
	__read_only image2d_t imageB)
{
	const int x = get_global_id(0), y = get_global_id(1);
	if (x >= camA.width || y >= camA.height)
		return;
	const int pixIdx = y*camA.width + x;
	float convergePix = 0.f;
	uchar convergeMask = 0;
	// a masked-out pixel of A never seeds a sample
	const float depthA = depthMapA[pixIdx];
	if ((!hasKeepA || keepA[pixIdx]) && depthA > 0.f) {
		const float3 Xw = TransformC2W(&camA, TableRay(raysA, camA.width, x, y) * depthA);
		const float3 XcB = TransformW2C(&camB, Xw);
		const float pz = XcB.z;
		float2 projB;
		if (ProjectPoint(&camB, XcB, &projB)) {
			const float xB = projB.x, yB = projB.y;
			// the B-side border rule shared with the CPU (MeshRefine::IsDepthSimilar): the rounded tap read
			// below must lie inside the BORDER margin, tested in float before the int conversion
			if (xB >= (float)BORDER && yB >= (float)BORDER &&
				xB < (float)(camB.width - BORDER - 1) && yB < (float)(camB.height - BORDER - 1)) {
				const int ixB = (int)floor(xB), iyB = (int)floor(yB);
				const int k = (xB - (float)ixB >= 0.5f ? 1 : 0) + (yB - (float)iyB >= 0.5f ? 2 : 0);
				const int tapX = ixB + (k & 1), tapY = iyB + (k >> 1);
				const int tapIdxB = tapY*camB.width + tapX;
				const uint idxFaceB = faceMapB[tapIdxB];
				// the same rounded tap gates the B-side keep-mask
				if (idxFaceB != NO_ID &&
					PixelDepth(vertices, faces, idxFaceB, &camB, tapX, tapY)*1.0002f >= pz &&
					(!hasKeepB || keepB[tapIdxB])) {
					convergePix = SAMPLE(imageB, &camB, xB + 0.5f, yB + 0.5f);
					convergeMask = 1;
				}
			}
		}
	}
	imageAB[pixIdx] = convergePix;
	mask[pixIdx] = convergeMask;
}


// the window statistics of SceneRefineCommon.h (Refine::WindowStatsFromSums, ZnccAndDerivative,
// ZnccReliability), expression for expression, the divisions and the square root correctly rounded
typedef struct {
	float muA, muB; // window means
	float varA, varB; // window variances, floored at VAR_FLOOR
	float cov; // window covariance
} WindowStats;

inline float ZnccReliability(const float varA, const float varB)
{
	const float minVar = varA < varB ? varA : varB;
	return div_cr(minVar, minVar + RELIABILITY_VAR_OFFSET);
}

inline bool WindowStatsFromSums(const float n, const float sA, const float sB, const float sAA, const float sBB, const float sAB,
	const float gateMeanDiff, const float gateVarRatio, WindowStats* s)
{
	if (n < (float)MIN_WINDOW_COUNT)
		return false;
	const float invN = div_cr(1.f, n);
	s->muA = sA*invN;
	s->muB = sB*invN;
	const float vA = sAA*invN - s->muA*s->muA, vB = sBB*invN - s->muB*s->muB;
	s->varA = vA > VAR_FLOOR ? vA : VAR_FLOOR;
	s->varB = vB > VAR_FLOOR ? vB : VAR_FLOOR;
	const float meanDiff = s->muA > s->muB ? s->muA - s->muB : s->muB - s->muA;
	if (gateMeanDiff > 0.f && meanDiff > gateMeanDiff)
		return false;
	if (gateVarRatio > 0.f && (s->varA > gateVarRatio*s->varB || s->varB > gateVarRatio*s->varA))
		return false;
	s->cov = sAB*invN - s->muA*s->muB;
	return true;
}

inline void ZnccAndDerivative(const WindowStats* s, const float n, const float pixA, const float pixB,
	float* zncc, float* dzncc, float* conf)
{
	const float invSqrtVAVB = div_cr(1.f, sqrt_cr(s->varA*s->varB));
	*zncc = s->cov*invSqrtVAVB;
	const float dZ = (pixA - s->muA)*invSqrtVAVB - div_cr((*zncc)*(pixB - s->muB), s->varB);
	*conf = ZnccReliability(s->varA, s->varB);
	*dzncc = -(*conf)*dZ*div_cr((float)WINDOW_AREA, n);
}

// one texel of a view's image, 0 outside the view (the CPU's MeshRefine::BilinearGradient convention)
inline float TexelOrZero(__read_only image2d_t img, const Camera* cam, const int x, const int y)
{
	if (x < 0 || x >= cam->width || y < 0 || y >= cam->height)
		return 0.f;
	return read_imagef(img, (int2)(x, y)).x;
}

// the per-pixel half of the photometric gradient (CUDA's computePhotoPixel): g, the scalar the covering face's
// three corners share before their barycentrics; false if the surface is seen at a grazing angle. gradMode is
// OPTREFINE::nImageGradient: image B differenced directly (1 central, 3 derivative of the bilinear interpolant),
// or the precomputed stencil images (0, 2)
inline bool ComputePhotoPixel(const float3 camRay, const float depth, const float3 normal, const float dz,
	const Camera* camA, const Camera* camB,
	__read_only image2d_t imageB, __read_only image2d_t gradXB, __read_only image2d_t gradYB,
	const int gradMode, const float regScale, float* g)
{
	// view direction in world space (normalized like Eigen's normalized(); never zero, its z is 1 before rotation)
	const float3 worldDir = RotateC2W(camA, camRay);
	const float3 viewDir = Div3(worldDir, sqrt_cr(Dot3(worldDir, worldDir)));
	const float viewDotNormal = Dot3(viewDir, normal);
	if (viewDotNormal > -0.1f)
		return false;
	// back-project to 3D and forward-project to camera B (in front of B: the warp masked the pixel in)
	const float3 XcB = TransformW2C(camB, TransformC2W(camA, camRay*depth));
	const float pz = XcB.z;
	float2 projB;
	ProjectPoint(camB, XcB, &projB);
	// Jacobian d(u,v)/d(X_world): KR = K*R, p = K*Xc_B the projection before the perspective divide
	// (K's zeros add nothing, so the rows are fx*R0 + cx*R2, fy*R1 + cy*R2, R2)
	const float3 R0 = (float3)(camB->R[0], camB->R[1], camB->R[2]);
	const float3 R1 = (float3)(camB->R[3], camB->R[4], camB->R[5]);
	const float3 R2 = (float3)(camB->R[6], camB->R[7], camB->R[8]);
	const float3 KR0 = camB->fx*R0 + camB->cx*R2;
	const float3 KR1 = camB->fy*R1 + camB->cy*R2;
	const float px = camB->fx*XcB.x + camB->cx*XcB.z;
	const float py = camB->fy*XcB.y + camB->cy*XcB.z;
	const float pz2 = pz*pz;
	const float3 dudX = Div3(KR0*pz - R2*px, pz2);
	const float3 dvdX = Div3(KR1*pz - R2*py, pz2);
	// image derivatives at the projected point (+0.5: the texel-centre convention, see ImageMeshWarp)
	float dx, dy;
	if (gradMode == 1) {
		const float u = projB.x + 0.5f, v = projB.y + 0.5f;
		dx = 0.5f*(SAMPLE(imageB, camB, u + 1.f, v) - SAMPLE(imageB, camB, u - 1.f, v));
		dy = 0.5f*(SAMPLE(imageB, camB, u, v + 1.f) - SAMPLE(imageB, camB, u, v - 1.f));
	} else if (gradMode == 3) {
		// the derivative of the bilinear interpolant from the four texels around the point
		const int x0 = (int)floor(projB.x), y0 = (int)floor(projB.y);
		const float fx = projB.x - (float)x0, fy = projB.y - (float)y0;
		const float v00 = TexelOrZero(imageB, camB, x0, y0), v01 = TexelOrZero(imageB, camB, x0+1, y0);
		const float v10 = TexelOrZero(imageB, camB, x0, y0+1), v11 = TexelOrZero(imageB, camB, x0+1, y0+1);
		dx = (1.f - fy)*(v01 - v00) + fy*(v11 - v10);
		dy = (1.f - fx)*(v10 - v00) + fx*(v11 - v01);
	} else {
		dx = SAMPLE(gradXB, camB, projB.x + 0.5f, projB.y + 0.5f);
		dy = SAMPLE(gradYB, camB, projB.x + 0.5f, projB.y + 0.5f);
	}
	// 3D gradient = dzncc * J^T * [dx, dy], projected along the view direction and scaled by 1/dot(viewDir, normal)
	const float3 grad = dz*(dx*dudX + dy*dvdX);
	*g = regScale*div_cr(Dot3(grad, viewDir), viewDotNormal);
	#if GEGENPROBE_REFINE
	*g = -*g; // counter-check of ENTWURF 10.14 Nr. 1 and 3: the photometric term pushes the wrong way
	#endif
	return true;
}

// ComputeWindowStats: 16x16 work-items per group, one per pixel of A: the six masked window sums, the two
// rejection gates, ZNCC and its derivative, this pair-direction's reliability partials and the pixel's
// photometric term, in one pass over the 7x7 window (CUDA's kernelComputeWindowStats). Only warped pixels enter
// the sums. A contributing pixel adds its term to the reference view's per-pixel sum over its pair-directions and
// sets this direction's bit, for the one accumulation per reference view (AccumulateFacePhoto). The group's two
// partial sums go into its OWN slot (a fixed tree), folded in slot order by ReduceBlockSums: S is reproducible
#define BLOCK 16
#define TILE (BLOCK + 2*HALF_SIZE)
#if TILE > 32
#error "the mask bits of a tile row are one 32-bit word"
#endif
__kernel __attribute__((reqd_work_group_size(BLOCK, BLOCK, 1)))
void ComputeWindowStats(
	__global const uchar* restrict mask,
	__global float* restrict gradSum, // the contributing pixels' terms g, summed over the view's directions
	__global uint* restrict dirBits, // per pixel, the bits of the view's directions it contributes to
	const uint dirBit, // this direction's bit
	__global float* restrict blockSums, // 2 floats per group from float blockOffset on: this direction's partials
	const uint blockOffset,
	__read_only image2d_t imageA,
	__global const float* restrict imageAB,
	__global const float* restrict normals,
	__global const uint* restrict faceMap,
	__global const float* restrict depthMap,
	__global const float* restrict raysA, // PixelRays of view A
	const Camera camA,
	const Camera camB,
	__read_only image2d_t imageB,
	__read_only image2d_t gradXB,
	__read_only image2d_t gradYB,
	const int gradMode,
	const float regScale,
	const float gateMeanDiff, const float gateVarRatio)
{
	__local float2 sAB[TILE*TILE]; // (image A, warped B) of the tile, zeros where not warped
	__local uint sRow[TILE]; // per tile row, bit i set iff sample i of the row is warped
	__local float sSumR[BLOCK*BLOCK], sSumRZ[BLOCK*BLOCK];
	__local int anyMasked;
	const int width = camA.width, height = camA.height;
	const int lx = get_local_id(0), ly = get_local_id(1), tid = ly*BLOCK + lx;
	const int x = get_global_id(0), y = get_global_id(1);
	const int idxBlock = get_group_id(1)*get_num_groups(0) + get_group_id(0);
	blockSums += blockOffset;
	if (tid == 0)
		anyMasked = 0;
	if (tid < TILE)
		sRow[tid] = 0u;
	barrier(CLK_LOCAL_MEM_FENCE);
	// the 7x7 windows of the group's 16x16 pixels overlap, so the (image A, warped B) pair and the mask bit of the
	// 22x22 tile they span are staged in local memory once; an invalid sample is staged as zeros
	const int x0 = get_group_id(0)*BLOCK - HALF_SIZE, y0 = get_group_id(1)*BLOCK - HALF_SIZE;
	bool any = false;
	for (int i = tid; i < TILE*TILE; i += BLOCK*BLOCK) {
		const int gx = x0 + i % TILE, gy = y0 + i / TILE;
		float a = 0.f, b = 0.f;
		if (gx >= 0 && gy >= 0 && gx < width && gy < height && mask[gy*width + gx] == 1) {
			a = read_imagef(imageA, (int2)(gx, gy)).x;
			b = imageAB[gy*width + gx];
			atomic_or(&sRow[i / TILE], 1u << (i % TILE));
			any = true;
		}
		sAB[i] = (float2)(a, b);
	}
	if (any)
		atomic_or(&anyMasked, 1);
	barrier(CLK_LOCAL_MEM_FENCE);
	// a tile without a single masked sample (most tiles) writes its zeros and leaves, the whole group together
	if (anyMasked == 0) {
		if (tid == 0) {
			blockSums[idxBlock*2 + 0] = 0.f;
			blockSums[idxBlock*2 + 1] = 0.f;
		}
		return;
	}
	// this work-item's contribution to the group's reliability sums: 0 outside the image, the border, the mask
	// or the gates, exactly the pixels the CPU's ScoreMesh S skips; every work-item reaches the reduction
	float contribR = 0.f, contribRZ = 0.f;
	if (x < width && y < height) {
		const int pixIdx = y*width + x;
		float g = 0.f;
		bool contributes = false;
		// the pixel's own mask bit (it is inside the view, so staged exactly as mask[pixIdx] == 1)
		if (x >= HALF_SIZE && y >= HALF_SIZE && x < width - HALF_SIZE && y < height - HALF_SIZE &&
			((sRow[ly + HALF_SIZE] >> (lx + HALF_SIZE)) & 1u)) {
			const int centre = (ly + HALF_SIZE)*TILE + lx + HALF_SIZE;
			// the count of warped samples in the window: a float sum of 0s and 1s is exact, so the integer count
			// of the mask bits is the same number
			uint count = 0u;
			for (int dy = 0; dy <= 2*HALF_SIZE; ++dy)
				count += popcount((sRow[ly + dy] >> lx) & ((1u << (2*HALF_SIZE+1)) - 1u));
			const float n = (float)count;
			float sumA = 0.f, sumB = 0.f, sumAA = 0.f, sumBB = 0.f, sumAB = 0.f;
			for (int dy = -HALF_SIZE; dy <= HALF_SIZE; ++dy) {
				const int row = centre + dy*TILE;
				for (int dx = -HALF_SIZE; dx <= HALF_SIZE; ++dx) {
					const float2 ab = sAB[row + dx];
					const float a = ab.x, b = ab.y;
					sumA += a; sumB += b; sumAA += a*a; sumBB += b*b; sumAB += a*b;
				}
			}
			WindowStats s;
			if (WindowStatsFromSums(n, sumA, sumB, sumAA, sumBB, sumAB, gateMeanDiff, gateVarRatio, &s)) {
				float zn, dz, cf;
				ZnccAndDerivative(&s, n, sAB[centre].x, sAB[centre].y, &zn, &dz, &cf);
				contribR = cf;
				contribRZ = cf*(1.f - zn);
				// mask==1 means the rasterizer covered this pixel, so the face map holds the covering face; a
				// grazing view of it contributes to S (like the CPU) but no photometric term
				const float depth = depthMap[pixIdx];
				if (ComputePhotoPixel(TableRay(raysA, width, x, y), depth, vload3(faceMap[pixIdx], normals), dz,
						&camA, &camB, imageB, gradXB, gradYB, gradMode, regScale, &g))
					contributes = true;
			}
		}
		if (contributes) {
			gradSum[pixIdx] += g;
			dirBits[pixIdx] |= dirBit;
		}
	}
	sSumR[tid] = contribR;
	sSumRZ[tid] = contribRZ;
	barrier(CLK_LOCAL_MEM_FENCE);
	for (int stride = (BLOCK*BLOCK) >> 1; stride > 0; stride >>= 1) {
		if (tid < stride) {
			sSumR[tid] += sSumR[tid + stride];
			sSumRZ[tid] += sSumRZ[tid + stride];
		}
		barrier(CLK_LOCAL_MEM_FENCE);
	}
	if (tid == 0) {
		blockSums[idxBlock*2 + 0] = sSumR[0];
		blockSums[idxBlock*2 + 1] = sSumRZ[0];
	}
}
#undef TILE
#undef BLOCK


// AccumulateFacePhoto: one work-item per face the reference view owns (its slice of the tile-sorted owner list),
// once per reference view after all its pair-directions: the atomic-free photometric accumulation (CUDA's
// kernelAccumulateFacePhoto). The work-item reduces its own face's pixels, in raster order, and folds them into
// the face's private slots, which persist across the reference views of one evaluation (one writer per face, in
// launch order). The face is projected again exactly as the rasterizer did, and a pixel whose face map entry is
// this face gets its barycentrics and depth from the same PixelBary call, bit for bit.
// Each direction counts once per vertex it reaches (the CPU's photoGradNorm += 1 per pair-direction): instead of
// CUDA's 64-bit stamp (group, bits) swapped in with a 64-bit atomicCAS, which this device does not have, every
// vertex has one 32-bit word with the bits of the current group's directions that already reached it, cleared by
// the host before every group; a face adds the bits it brings that are new (atomic_or returns the old word) to
// the vertex's integer count. The same count whatever the schedule.
// A face whose box holds more than BIG_FACE_AREA pixels goes to the list of AccumulateFacePhotoBig instead (see
// the rasterizer), which gives it a work-group: its work-items compute the terms of RASTER_GROUP consecutive
// pixels of a row at a time, and the first work-item adds them in raster order, the very sequence of float
// additions of one work-item, so the same sums bit for bit. The list overflows only beyond bigCapacity faces;
// those past it the work-item does itself.
inline void CountDirections(__global uint* restrict dirWord, __global uint* restrict vertexCount, const uint v, const uint bits)
{
	const uint added = bits & ~atomic_or(&dirWord[v], bits);
	if (added)
		atomic_add(&vertexCount[v], popcount(added));
}

__kernel void AccumulateFacePhoto(
	__global const float* restrict vertices,
	__global const uint* restrict faces,
	__global const uint* restrict ownerList, // the reference view's owner faces
	__global const uint* restrict ownerOffsets, // their number in ownerOffsets[parts]
	const uint parts,
	__global const uint* restrict faceMap,
	__global const float* restrict gradSum,
	__global const uint* restrict dirBits,
	__global float* restrict faceAcc, // 3 per face: Sum over the face's pixels and directions of g_p*b_c, one per corner
	__global float* restrict facePixels, // 1 per face: how many (pixel, direction) terms contributed (0 = nothing)
	__global float* restrict faceFoot, // 1 per face: min footprint over the face's pixels; only read where facePixels > 0
	__global uint* restrict dirWord, // 1 per vertex: the directions of this group that reached it (0 before the group)
	__global uint* restrict vertexCount, // 1 per vertex: how many directions reached it
	__global uint* restrict bigList, // the big faces for AccumulateFacePhotoBig
	__global uint* restrict bigCount, // their number (0 before the launch)
	const uint bigCapacity,
	const Camera camA)
{
	const uint idx = get_global_id(0);
	if (idx >= ownerOffsets[parts])
		return;
	const uint f = ownerList[idx];
	const uint3 face = vload3(f, faces);
	// it owns a pixel, so the rasterizer's projection of it succeeded
	ProjectedFace pf;
	int ixMin = 0, ixMax = -1, iyMin = 0, iyMax = -1;
	if (!ProjectFace(vertices, face, &camA, &pf) || !FaceBBox(&pf, &camA, &ixMin, &ixMax, &iyMin, &iyMax))
		return;
	if (BigFace(ixMin, ixMax, iyMin, iyMax) && ListBigFace(bigList, bigCount, bigCapacity, f))
		return; // AccumulateFacePhotoBig
	float sum0 = 0.f, sum1 = 0.f, sum2 = 0.f;
	float pixels = 0.f, foot = FLT_MAX;
	uint faceBits = 0u;
	for (int iy = iyMin; iy <= iyMax; ++iy) {
		int xa, xb;
		if (!RowSpan(&pf, iy, ixMin, ixMax, &xa, &xb))
			continue;
		for (int ix = xa; ix <= xb; ++ix) {
			const int pixIdx = iy*camA.width + ix;
			if (faceMap[pixIdx] != f)
				continue;
			const uint m = dirBits[pixIdx];
			if (m == 0u)
				continue;
			float nb0, nb1, nb2, depth;
			if (!PixelBary(ix, iy, &pf, &nb0, &nb1, &nb2, &depth))
				continue; // never: the pixel's minimum was this face's, computed by this very call
			const float g = gradSum[pixIdx];
			sum0 += g*nb0;
			sum1 += g*nb1;
			sum2 += g*nb2;
			// footprint at camera A (Camera::GetFootprintWorld = depth/focalLength), min over every contributing
			// pixel of every pair-direction like the CPU's min-of-mins
			foot = fmin(foot, div_cr(depth, camA.fx));
			pixels += (float)popcount(m);
			faceBits |= m;
		}
	}
	if (pixels == 0.f)
		return; // nothing to fold in; the slots keep what the earlier groups left
	faceAcc[f*3 + 0] += sum0;
	faceAcc[f*3 + 1] += sum1;
	faceAcc[f*3 + 2] += sum2;
	facePixels[f] += pixels;
	faceFoot[f] = fmin(faceFoot[f], foot);
	CountDirections(dirWord, vertexCount, face.x, faceBits);
	CountDirections(dirWord, vertexCount, face.y, faceBits);
	CountDirections(dirWord, vertexCount, face.z, faceBits);
}

__kernel __attribute__((reqd_work_group_size(RASTER_GROUP, 1, 1)))
void AccumulateFacePhotoBig(
	__global const float* restrict vertices,
	__global const uint* restrict faces,
	__global const uint* restrict bigList,
	__global const uint* restrict bigCount,
	const uint bigCapacity,
	__global const uint* restrict faceMap,
	__global const float* restrict gradSum,
	__global const uint* restrict dirBits,
	__global float* restrict faceAcc,
	__global float* restrict facePixels,
	__global float* restrict faceFoot,
	__global uint* restrict dirWord,
	__global uint* restrict vertexCount,
	const Camera camA)
{
	// one pixel's terms per work-item: g*b per corner and the directions as a float, all -0 where the pixel adds
	// nothing (x + -0 is x for every x, so adding them is the loop's skipping them); the footprint's min and the
	// directions' or need no order, each work-item keeps its own and the first one folds them per face
	// (the -0 after the last pixel that adds something are not even added: sLast, -1 if none, so a run of pixels
	// that other faces cover costs no additions)
	__local float4 sTerms[RASTER_GROUP];
	__local float sFoot[RASTER_GROUP];
	__local uint sBits[RASTER_GROUP];
	__local int sLast;
	const int lid = (int)get_local_id(0);
	if (lid == 0)
		sLast = -1;
	barrier(CLK_LOCAL_MEM_FENCE);
	const uint n = BigListed(bigCount, bigCapacity, true);
	for (uint i = get_group_id(0); i < n; i += get_num_groups(0)) {
		const uint f = bigList[i];
		const uint3 face = vload3(f, faces);
		ProjectedFace pf;
		int ixMin = 0, ixMax = -1, iyMin = 0, iyMax = -1;
		if (!ProjectFace(vertices, face, &camA, &pf) || !FaceBBox(&pf, &camA, &ixMin, &ixMax, &iyMin, &iyMax))
			continue; // never: AccumulateFacePhoto listed it after the same tests (the same for the whole group)
		// the first work-item's running sums, as in AccumulateFacePhoto
		float sum0 = 0.f, sum1 = 0.f, sum2 = 0.f, pixels = 0.f;
		float foot = FLT_MAX;
		uint faceBits = 0u;
		for (int iy = iyMin; iy <= iyMax; ++iy) {
			int xa, xb;
			if (!RowSpan(&pf, iy, ixMin, ixMax, &xa, &xb))
				continue; // the same for the whole group
			for (int x0 = xa; x0 <= xb; x0 += RASTER_GROUP) {
				const int ix = x0 + lid;
				float4 t = (float4)(-0.f);
				if (ix <= xb) {
					const int pixIdx = iy*camA.width + ix;
					if (faceMap[pixIdx] == f) {
						const uint m = dirBits[pixIdx];
						float nb0, nb1, nb2, depth;
						if (m != 0u && PixelBary(ix, iy, &pf, &nb0, &nb1, &nb2, &depth)) { // PixelBary never fails here
							const float g = gradSum[pixIdx];
							t = (float4)(g*nb0, g*nb1, g*nb2, (float)popcount(m));
							foot = fmin(foot, div_cr(depth, camA.fx));
							faceBits |= m;
							atomic_max(&sLast, lid);
						}
					}
				}
				sTerms[lid] = t;
				barrier(CLK_LOCAL_MEM_FENCE);
				if (lid == 0) {
					// the terms in raster order, the same float additions as AccumulateFacePhoto's loop; in blocks of 16
					// with the loads first (the compiler does not unroll the loop), every entry past sLast is a -0
					const int numPixels = sLast + 1;
					for (int k = 0; k < numPixels; k += 16) {
						float4 tk[16];
						for (int j = 0; j < 16; ++j)
							tk[j] = sTerms[k + j];
						for (int j = 0; j < 16; ++j) {
							sum0 += tk[j].x;
							sum1 += tk[j].y;
							sum2 += tk[j].z;
							pixels += tk[j].w;
						}
					}
					sLast = -1;
				}
				barrier(CLK_LOCAL_MEM_FENCE);
			}
		}
		sFoot[lid] = foot;
		sBits[lid] = faceBits;
		barrier(CLK_LOCAL_MEM_FENCE);
		if (lid == 0) {
			for (int k = 1; k < RASTER_GROUP; ++k) {
				foot = fmin(foot, sFoot[k]);
				faceBits |= sBits[k];
			}
			if (pixels != 0.f) {
				faceAcc[f*3 + 0] += sum0;
				faceAcc[f*3 + 1] += sum1;
				faceAcc[f*3 + 2] += sum2;
				facePixels[f] += pixels;
				faceFoot[f] = fmin(faceFoot[f], foot);
				CountDirections(dirWord, vertexCount, face.x, faceBits);
				CountDirections(dirWord, vertexCount, face.y, faceBits);
				CountDirections(dirWord, vertexCount, face.z, faceBits);
			}
		}
		barrier(CLK_LOCAL_MEM_FENCE); // sFoot/sBits are free for the next face
	}
}


// ReduceBlockSums: one work-group of GROUP_SIZE, once per evaluation after every pair-direction: the per-group
// partials of all of them (each direction's groups in their own slots, in launch order) folded into the two sums S
// is computed from, in a fixed order (strided per work-item, then a fixed tree), so S is the same on every run.
// The sums go to float offset sumsOffset of the terms
__kernel __attribute__((reqd_work_group_size(GROUP_SIZE, 1, 1)))
void ReduceBlockSums(
	__global const float* restrict blockSums,
	const uint numSlots,
	__global float* restrict terms,
	const uint sumsOffset)
{
	__local float sR[GROUP_SIZE], sRZ[GROUP_SIZE];
	const uint tid = get_local_id(0);
	float r = 0.f, rz = 0.f;
	for (uint i = tid; i < numSlots; i += GROUP_SIZE) {
		r += blockSums[i*2 + 0];
		rz += blockSums[i*2 + 1];
	}
	sR[tid] = r;
	sRZ[tid] = rz;
	barrier(CLK_LOCAL_MEM_FENCE);
	for (uint stride = GROUP_SIZE >> 1; stride > 0; stride >>= 1) {
		if (tid < stride) {
			sR[tid] += sR[tid + stride];
			sRZ[tid] += sRZ[tid + stride];
		}
		barrier(CLK_LOCAL_MEM_FENCE);
	}
	if (tid == 0) {
		terms[sumsOffset + 0] = sR[0];
		terms[sumsOffset + 1] = sRZ[0];
	}
}


// GatherVertexPhoto: one work-item per vertex, once per evaluation after every pair-direction: the vertex's
// incident faces walked in the fixed order Mesh::ListIncidentFaces produced and their slots folded in, a fixed
// sequence of float additions (CUDA's kernelGatherVertexPhoto). Every corner whose vertex id matches counts (a
// degenerate face may list the vertex twice). The footprint is 0 exactly where no face contributed, i.e. where no
// direction counted the vertex. Writes the photometric gradient, the direction count (as float) and the
// footprint into the terms at their float offsets
__kernel void GatherVertexPhoto(
	__global const uint* restrict faces,
	__global const float* restrict normals,
	__global const uint* restrict vertFaces,
	__global const uint* restrict vertFaceSizes,
	__global const uint* restrict vertFacePointers,
	__global const float* restrict faceAcc,
	__global const float* restrict facePixels,
	__global const float* restrict faceFoot,
	__global const uint* restrict vertexCount,
	__global float* restrict terms,
	const uint photoGradOffset, const uint photoCountOffset, const uint footprintOffset,
	const uint numVertices)
{
	const uint v = get_global_id(0);
	if (v >= numVertices)
		return;
	const uint ptr = vertFacePointers[v];
	const uint numIncident = vertFaceSizes[v];
	float3 grad = (float3)(0.f);
	float foot = FLT_MAX;
	bool seen = false;
	for (uint i = 0; i < numIncident; ++i) {
		const uint idxFace = vertFaces[ptr + i];
		if (facePixels[idxFace] == 0.f)
			continue; // nothing was accumulated, so every other slot of this face is a zero
		const uint3 face = vload3(idxFace, faces);
		const float3 normal = vload3(idxFace, normals);
		if (face.x == v) grad += normal*faceAcc[idxFace*3 + 0];
		if (face.y == v) grad += normal*faceAcc[idxFace*3 + 1];
		if (face.z == v) grad += normal*faceAcc[idxFace*3 + 2];
		foot = fmin(foot, faceFoot[idxFace]);
		seen = true;
	}
	vstore3(grad, v, terms + photoGradOffset);
	terms[photoCountOffset + v] = (float)vertexCount[v];
	terms[footprintOffset + v] = seen ? foot : 0.f;
}


// ComputeSmoothnessGradient: one work-item per vertex, (1/N)*sum(neighbors - vertex), the CPU's
// MeshRefine::ComputeSmoothnessGradient1/2; mode != 0 adds the valence weighting of level 2. A boundary
// vertex's own gradient is zero, but sizes[] holds its TRUE valence, which the valence-weighted sum of its
// neighbours divides by (kernelComputeSmoothnessGradient). The input points and the output start at the given
// float offsets of their buffers (the bi-Laplacian reads the Laplacian from the same buffer it writes to)
__kernel void ComputeSmoothnessGradient(
	__global const float* vertices,
	const uint verticesOffset,
	__global const uint* restrict vertVertices,
	__global const uint* restrict vertSizes,
	__global const uint* restrict vertPointers,
	__global const uchar* restrict vertBoundary,
	__global float* smoothGrad,
	const uint smoothGradOffset,
	const uint numVertices,
	const uint mode)
{
	vertices += verticesOffset;
	smoothGrad += smoothGradOffset;
	const uint v = get_global_id(0);
	if (v >= numVertices)
		return;
	const uint numNeighbors = vertSizes[v];
	if (vertBoundary[v] || numNeighbors == 0) {
		vstore3((float3)(0.f), v, smoothGrad);
		return;
	}
	const uint ptr = vertPointers[v];
	// differences rather than coordinates, which would lose precision to the subtraction of the centre
	const float invN = div_cr(1.f, (float)numNeighbors);
	const float3 center = vload3(v, vertices);
	float3 result = (float3)(0.f);
	float totalWeight = 1.f;
	for (uint i = 0; i < numNeighbors; ++i) {
		const uint ni = vertVertices[ptr + i];
		result += vload3(ni, vertices) - center;
		// 1/(Ni*N), Ni the neighbour's true valence (boundary neighbours included)
		if (mode != 0)
			totalWeight += div_cr(invN, (float)vertSizes[ni]);
	}
	result *= invN;
	if (mode != 0)
		result = Div3(result, totalWeight);
	vstore3(result, v, smoothGrad);
}


// ComputeFaceNormal: one work-item per face, the unit normal (e1 x e2 normalized like Eigen's normalized():
// unchanged if zero)
__kernel void ComputeFaceNormal(
	__global const float* restrict vertices,
	__global const uint* restrict faces,
	__global float* restrict normals,
	const uint numFaces)
{
	const uint f = get_global_id(0);
	if (f >= numFaces)
		return;
	const uint3 face = vload3(f, faces);
	const float3 v0 = vload3(face.x, vertices);
	const float3 e1 = vload3(face.y, vertices) - v0;
	const float3 e2 = vload3(face.z, vertices) - v0;
	const float3 n = (float3)(e1.y*e2.z - e1.z*e2.y, e1.z*e2.x - e1.x*e2.z, e1.x*e2.y - e1.y*e2.x);
	const float sq = (n.x*n.x + n.y*n.y) + n.z*n.z;
	vstore3(sq > 0.f ? Div3(n, sqrt_cr(sq)) : n, f, normals);
}


// FaceHistogram: one work-item per pixel of one view's face map, the rasterized area of every face in it in
// pixels (integer atomics, exact whatever the schedule)
__kernel void FaceHistogram(
	__global const uint* restrict faceMap,
	__global uint* restrict hist,
	const uint numPixels)
{
	const uint p = get_global_id(0);
	if (p >= numPixels)
		return;
	const uint f = faceMap[p];
	if (f != NO_ID)
		atomic_inc(&hist[f]);
}


// ReduceFaceAreasPair: one work-item per face, once per pair: the smaller of the face's two rasterized areas
// in the pair folded into the largest over the pairs, exactly ReduceFaceAreasOverPairs
// (SceneRefineCommon.cpp), the truncation to 16 bits included
__kernel void ReduceFaceAreasPair(
	__global const uint* restrict histA,
	__global const uint* restrict histB,
	__global ushort* restrict maxAreas,
	const uint numFaces)
{
	const uint f = get_global_id(0);
	if (f >= numFaces)
		return;
	const ushort a = (ushort)histA[f], b = (ushort)histB[f];
	const ushort pairArea = a < b ? a : b;
	if (maxAreas[f] < pairArea)
		maxAreas[f] = pairArea;
}
