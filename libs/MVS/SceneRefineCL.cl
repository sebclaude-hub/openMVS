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
// So far: the face normals, the Laplacian and bi-Laplacian of the vertices, and the per-face areas of the
// rasterized views (FaceHistogram, ReduceFaceAreasPair); the rasterization and the photometric
// evaluation are not ported yet (SceneRefineCL.cpp refuses the refinement before it needs them).

#pragma OPENCL FP_CONTRACT OFF

#define NO_ID 0xFFFFFFFFu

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
