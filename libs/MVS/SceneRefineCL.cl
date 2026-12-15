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
// So far: the rasterization of the mesh into the views (ProjectMeshDepth/Face/Owners), the face normals, the
// Laplacian and bi-Laplacian of the vertices, and the per-face areas of the rasterized views (FaceHistogram,
// ReduceFaceAreasPair); the photometric evaluation is not ported yet (SceneRefineCL.cpp refuses the
// refinement before it needs it).
//
// Build options: BORDER (Refine::Border, the margin of the views no face is rasterized into), set by the host.

#pragma OPENCL FP_CONTRACT OFF

#define NO_ID 0xFFFFFFFFu

#ifndef BORDER
#error "BORDER (Refine::Border) has to be defined by the host"
#endif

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

// The rasterizer: one work-item per face, the whole mesh into one view, in three passes over the same
// arithmetic (CUDA does two with a 64-bit atomicMin of (depth bits << 32 | face id), which this device does
// not have). Pass 1 (ProjectMeshDepth) atomic_min's the depth bits into every covered pixel (the depth is
// positive, so its bits order like the float; the host presets 0xFFFFFFFF), pass 2 (ProjectMeshFace)
// atomic_min's the face id into the pixels whose minimum is the face's own depth (the host presets the face
// map to NO_ID): together exactly the lexicographic minimum (depth, id) of CUDA's key, the same face map.
// Pass 3 (ProjectMeshOwners, only where the owner bits are wanted) sets the face's bit in the view's owner
// words iff it won at least one pixel (CUDA's ballot): one atomic_or per face, into words the host zeroed.

__kernel void ProjectMeshDepth(
	__global const float* restrict vertices,
	__global const uint* restrict faces,
	__global uint* restrict depthBits,
	const Camera cam,
	const uint numFaces)
{
	const uint f = get_global_id(0);
	if (f >= numFaces)
		return;
	ProjectedFace pf;
	int ixMin, ixMax, iyMin, iyMax;
	if (!ProjectFace(vertices, vload3(f, faces), &cam, &pf) || !FaceBBox(&pf, &cam, &ixMin, &ixMax, &iyMin, &iyMax))
		return;
	for (int iy = iyMin; iy <= iyMax; ++iy) {
		for (int ix = ixMin; ix <= ixMax; ++ix) {
			float nb0, nb1, nb2, depth;
			if (PixelBary(ix, iy, &pf, &nb0, &nb1, &nb2, &depth))
				atomic_min(&depthBits[iy*cam.width + ix], as_uint(depth));
		}
	}
}

__kernel void ProjectMeshFace(
	__global const float* restrict vertices,
	__global const uint* restrict faces,
	__global const uint* restrict depthBits,
	__global uint* restrict faceMap,
	const Camera cam,
	const uint numFaces)
{
	const uint f = get_global_id(0);
	if (f >= numFaces)
		return;
	ProjectedFace pf;
	int ixMin, ixMax, iyMin, iyMax;
	if (!ProjectFace(vertices, vload3(f, faces), &cam, &pf) || !FaceBBox(&pf, &cam, &ixMin, &ixMax, &iyMin, &iyMax))
		return;
	for (int iy = iyMin; iy <= iyMax; ++iy) {
		for (int ix = ixMin; ix <= ixMax; ++ix) {
			float nb0, nb1, nb2, depth;
			if (!PixelBary(ix, iy, &pf, &nb0, &nb1, &nb2, &depth))
				continue;
			const int pixIdx = iy*cam.width + ix;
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

__kernel void ProjectMeshOwners(
	__global const float* restrict vertices,
	__global const uint* restrict faces,
	__global const uint* restrict faceMap,
	__global uint* restrict ownerBits,
	const uint ownerOffset,
	const Camera cam,
	const uint numFaces)
{
	ownerBits += ownerOffset; // the words of this view
	const uint f = get_global_id(0);
	if (f >= numFaces)
		return;
	ProjectedFace pf;
	int ixMin, ixMax, iyMin, iyMax;
	if (!ProjectFace(vertices, vload3(f, faces), &cam, &pf) || !FaceBBox(&pf, &cam, &ixMin, &ixMax, &iyMin, &iyMax))
		return;
	for (int iy = iyMin; iy <= iyMax; ++iy) {
		for (int ix = ixMin; ix <= ixMax; ++ix) {
			float nb0, nb1, nb2, depth;
			if (PixelBary(ix, iy, &pf, &nb0, &nb1, &nb2, &depth) && faceMap[iy*cam.width + ix] == f) {
				atomic_or(&ownerBits[f >> 5], 1u << (f & 31));
				return;
			}
		}
	}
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
