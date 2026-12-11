/*
* PatchMatchCL.cl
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


// OpenCL C 1.2 kernels of the OpenCL PatchMatch backend (PatchMatchCL.cpp), embedded into the
// library at configure time (PatchMatchCL_cl.h) and compiled at runtime by the driver.
//
// The scoring is the one of PatchMatchCUDA.cu (pinhole views), with two numerically stable but
// mathematically identical rewrites, so that the result agrees with a float reference on (almost)
// every hypothesis instead of only up to the cancellation noise of the original formulas:
//  - photometric: the NCC sums are centered, the reference patch on its center pixel and the target
//    patch on its own center texel (variance and covariance do not change under a shift);
//  - geometric: the reprojection offset is computed directly from the relative depth error and the
//    view center instead of as the difference of two absolute pixel positions; the first stage (up
//    to the sampled depth) is never contracted and uses correctly rounded divisions.
// Images and depth-maps are image2d_array_t (CL_R/CL_FLOAT, one layer per view, the size of the largest
// view), bilinearly interpolated in software with the clamping of each view's own size.
//
// Random numbers: a 32-bit PCG per pixel as in PatchMatchMetal.metal (seeded x*1973 + y*9277 + 1234,
// uniform in [0,1) on a 2^-24 grid) instead of curand; the helpers drawing from it are never contracted
// and take correctly rounded square roots, so a host reference draws the same numbers.
//
// Build options of the PatchMatch kernels (InitializeScore, FilterPlanes; one program per pair):
//   -DNUM_VIEWS=n  the number of neighbor views (required, else only ScoreSamples is built)
//   -DGEOM=0|1     add the geometric consistency of the neighbor depth-maps to the costs
// Build options (negative tests only, never in production):
//   -DGEGENPROBE_PHOTO=1  the color sigma of the bilateral weights 0.1 instead of 25/255
//   -DGEGENPROBE_GEO=1    the depth-maps sampled without the texel-center offset
//   -DGEGENPROBE_RNG=1    the random seed 1235 instead of 1234
//   -DGEGENPROBE_FILTER=1 FilterPlanes ignores the cost threshold (drops only planes without depth)

#ifndef GEOM
#define GEOM 0
#endif
#ifndef GEGENPROBE_PHOTO
#define GEGENPROBE_PHOTO 0
#endif
#ifndef GEGENPROBE_GEO
#define GEGENPROBE_GEO 0
#endif
#ifndef GEGENPROBE_RNG
#define GEGENPROBE_RNG 0
#endif
#ifndef GEGENPROBE_FILTER
#define GEGENPROBE_FILTER 0
#endif


// D E F I N E S ///////////////////////////////////////////////////

#define fBadCost 1.2f
#define nSizeHalfWindow 4
#define nSizeStep 2
#define N_PATCH_SAMPLES 25 // ((2*nSizeHalfWindow)/nSizeStep+1)^2
#define maxDist 4.f // the largest geometric weight (reprojection error in pixels, saturated)
#define NO_LAYER 0xffffffffu // a view without depth-map

#if GEGENPROBE_PHOTO
#define sigmaColor (-1.f / (2.f * 0.1f * 0.1f))
#else
#define sigmaColor (-1.f / (2.f * 25.f/255.f * 25.f/255.f))
#endif

// texel (i, j) of layer l; i and j are already clamped to the view (sampler-less read, like texelFetch)
#define TEXEL(img, l, i, j) read_imagef(img, (int4)((i), (j), (int)(l), 0)).x


// S T R U C T S ///////////////////////////////////////////////////

// a view relative to the reference (PatchMatchCUDA ModelView and Camera): X_view = R*X_ref + t,
// R row-major, C = -R^T*t (computed in double on the host); imageLayer/depthLayer index the layers
// of the image and depth-map arrays (depthLayer NO_LAYER: no depth-map)
typedef struct {
	float fx, fy, cx, cy;
	float R[9];
	float t[3];
	float C[3];
	int width, height;
	uint imageLayer, depthLayer;
} View;

// the cached weights and sums of the reference patch around a pixel
typedef struct {
	float weight[N_PATCH_SAMPLES];
	float weightRefPix[N_PATCH_SAMPLES];
	float sumRef, bilateralWeightSum, varRef;
} RefPatchCache;


// F U N C T I O N S ///////////////////////////////////////////////

// quotient a/b correctly rounded on a device without CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT: the default
// quotient (up to 2.5 ulp in OpenCL C 1.2) corrected with its exact remainder and the reciprocal;
// normal range only (denormals are flushed anyway)
inline float div_cr(const float a, const float b)
{
	const float q = a / b;
	const float r = fma(-q, b, a);
	return fma(r, 1.f / b, q);
}

// bilinear interpolation with texel centers at i+0.5, the coordinates clamped to [-1, size] (NaN -> -1),
// the texel indices to the view; never contracted, so the weights are the same on every device
float Bilinear(__read_only image2d_array_t img, const uint layer, const int w, const int h, const float x, const float y)
{
	#pragma OPENCL FP_CONTRACT OFF
	float xb = x - 0.5f, yb = y - 0.5f;
	xb = xb > -1.f ? (xb < (float)w ? xb : (float)w) : -1.f;
	yb = yb > -1.f ? (yb < (float)h ? yb : (float)h) : -1.f;
	const float x0f = floor(xb), y0f = floor(yb);
	const float a = xb - x0f, b = yb - y0f;
	const int x0 = (int)x0f, y0 = (int)y0f;
	const int i0 = clamp(x0, 0, w - 1), i1 = clamp(x0 + 1, 0, w - 1);
	const int j0 = clamp(y0, 0, h - 1), j1 = clamp(y0 + 1, 0, h - 1);
	const float t00 = TEXEL(img, layer, i0, j0), t10 = TEXEL(img, layer, i1, j0);
	const float t01 = TEXEL(img, layer, i0, j1), t11 = TEXEL(img, layer, i1, j1);
	const float top = (1.f - a) * t00 + a * t10;
	const float bottom = (1.f - a) * t01 + a * t11;
	return (1.f - b) * top + b * bottom;
}

// the spatial part of ComputeBilateralWeight (PatchMatchCUDA.cu), row-major over the 5x5 patch samples
__constant float spatialLUT[N_PATCH_SAMPLES] = {
	0.169013f, 0.329193f, 0.411112f, 0.329193f, 0.169013f,
	0.329193f, 0.641180f, 0.800737f, 0.641180f, 0.329193f,
	0.411112f, 0.800737f, 1.000000f, 0.800737f, 0.411112f,
	0.329193f, 0.641180f, 0.800737f, 0.641180f, 0.329193f,
	0.169013f, 0.329193f, 0.411112f, 0.329193f, 0.169013f,
};

// ComputeRefPatchCache: bilateral weights and sums of the reference patch, centered on its center pixel
void ComputeRefPatchCache(__read_only image2d_array_t images, const uint layer, const int w, const int h,
	const int px, const int py, RefPatchCache* cache)
{
	const float refCenterPix = Bilinear(images, layer, w, h, (float)px + 0.5f, (float)py + 0.5f);
	float sumRef = 0.f, sumRefRef = 0.f, bws = 0.f;
	int idx = 0;
	for (int i = -nSizeHalfWindow; i <= nSizeHalfWindow; i += nSizeStep) {
		for (int j = -nSizeHalfWindow; j <= nSizeHalfWindow; j += nSizeStep) {
			const float refPix = Bilinear(images, layer, w, h, (float)(px + j) + 0.5f, (float)(py + i) + 0.5f);
			const float diff = refPix - refCenterPix;
			const float wgt = spatialLUT[idx] * exp(diff * diff * sigmaColor);
			const float wRef = wgt * diff;
			cache->weight[idx] = wgt;
			cache->weightRefPix[idx] = wRef;
			sumRef += wRef;
			sumRefRef += wRef * diff;
			bws += wgt;
			++idx;
		}
	}
	cache->sumRef = sumRef;
	cache->bilateralWeightSum = bws;
	cache->varRef = sumRefRef * bws - sumRef * sumRef;
}

// ScoreNCC: 1 - NCC in [0, 2], blended with the depth prior on low-textured patches
float ScoreNCC(const RefPatchCache* cache, const float sumTrg, const float sumTrgTrg, const float sumRefTrg,
	const float depth, const float lowDepth)
{
	if (lowDepth <= 0 && cache->varRef < 1e-8f)
		return fBadCost;
	const float varTrg = sumTrgTrg * cache->bilateralWeightSum - sumTrg * sumTrg;
	const float varRefTrg = cache->varRef * varTrg;
	if (varRefTrg < 1e-16f)
		return fBadCost;
	const float covarTrgRef = sumRefTrg * cache->bilateralWeightSum - cache->sumRef * sumTrg;
	float ncc = 1.f - covarTrgRef * rsqrt(varRefTrg);
	if (lowDepth > 0 && cache->varRef < 0.0025f) {
		const float dd = fabs(lowDepth - depth) / lowDepth;
		const float deltaDepth = dd < 0.5f ? dd : 0.5f;
		const float smoothSigmaDepth = -1.f / (1.f * 0.02f);
		const float factorDeltaDepth = exp(cache->varRef * smoothSigmaDepth);
		ncc = (1.f - factorDeltaDepth) * ncc + factorDeltaDepth * deltaDepth;
	}
	// min/max as a < b ? a : b, so a NaN stays NaN (and shows up) as in CUDA
	const float c2 = 2.f < ncc ? 2.f : ncc;
	return 0.f > c2 ? 0.f : c2;
}

// ScorePlane, pinhole: the homography of the plane (normal, depth at p) maps the reference ray frame
// F = [1/fx 0 u; 0 1/fy v; 0 0 1] of p into the view, HF = R*F + t*(n^T*F)/(n^T*X), M = K_view*HF;
// the target patch sums are centered on the target center texel
float ScorePlane(const RefPatchCache* cache, const float ifx, const float ify, const float u, const float v,
	__constant const View* view, __read_only image2d_array_t images, const float4 plane, const float lowDepth)
{
	const float n0 = plane.x, n1 = plane.y, n2 = plane.z;
	const float nX = plane.w * (n0 * u + (n1 * v + n2)); // n^T*X of the plane point at p
	if (nX >= 0.f)
		return fBadCost;
	const float a0 = (n0 * ifx) / nX, a1 = (n1 * ify) / nX, a2 = (n0 * u + (n1 * v + n2)) / nX; // (n^T*F)/nX
	float HF[9]; // row-major
	for (int r = 0; r < 3; ++r) {
		const float r0 = view->R[r * 3], r1 = view->R[r * 3 + 1], r2 = view->R[r * 3 + 2], tr = view->t[r];
		HF[r * 3 + 0] = r0 * ifx + tr * a0;
		HF[r * 3 + 1] = r1 * ify + tr * a1;
		HF[r * 3 + 2] = (r0 * u + (r1 * v + r2)) + tr * a2;
	}
	if (HF[8] <= 0.f)
		return fBadCost; // the patch center behind the view
	float M[9];
	for (int c = 0; c < 3; ++c) {
		M[c] = view->fx * HF[c] + view->cx * HF[6 + c];
		M[3 + c] = view->fy * HF[3 + c] + view->cy * HF[6 + c];
		M[6 + c] = HF[6 + c];
	}
	const float invZc = 1.f / M[8];
	const float ptX = M[2] * invZc, ptY = M[5] * invZc;
	if (ptX >= (float)view->width || ptX < 0.f || ptY >= (float)view->height || ptY < 0.f)
		return fBadCost;
	// the top-left patch sample and the steps along a patch row and down a patch column
	float3 X = (float3)(M[0] * -4.f + (M[1] * -4.f + M[2]), M[3] * -4.f + (M[4] * -4.f + M[5]), M[6] * -4.f + (M[7] * -4.f + M[8]));
	const float3 dx = (float3)(M[0], M[3], M[6]) * 2.f, dy = (float3)(M[1], M[4], M[7]) * 2.f;
	const uint layer = view->imageLayer;
	const int w = view->width, h = view->height;
	const float3 Xc = X + (dx + dy) * 2.f;
	const float trgCenter = Bilinear(images, layer, w, h, Xc.x / Xc.z + 0.5f, Xc.y / Xc.z + 0.5f);
	float sumTrg = 0.f, sumTrgTrg = 0.f, sumRefTrg = 0.f;
	float3 baseX = X;
	int idx = 0;
	for (int i = 0; i < 5; ++i) {
		for (int j = 0; j < 5; ++j) {
			const float invZ = 1.f / X.z;
			const float trgPix = Bilinear(images, layer, w, h, X.x * invZ + 0.5f, X.y * invZ + 0.5f) - trgCenter;
			const float wgt = cache->weight[idx];
			const float wTrg = wgt * trgPix;
			sumTrg += wTrg;
			sumTrgTrg += wTrg * trgPix;
			sumRefTrg += cache->weightRefPix[idx] * trgPix;
			++idx;
			X += dx;
		}
		baseX += dy;
		X = baseX;
	}
	return ScoreNCC(cache, sumTrg, sumTrgTrg, sumRefTrg, plane.w, lowDepth);
}

// GeometricConsistencyWeight: the forward-backward reprojection error of p through the view's depth-map,
// sqrt(d^2 + 2d) saturated at maxDist; the backprojected offset follows directly from the relative depth
// error e and the view center C, which avoids the cancellation of two absolute pixel positions
float GeometricConsistencyWeight(const float fx0, const float fy0, const float u, const float v,
	__constant const View* view, __read_only image2d_array_t depths, const float depth)
{
	if (view->depthLayer == NO_LAYER)
		return 0.f;
	float X1x, X1y, X1z, depth1;
	{
		// first stage, up to the sampled depth: exact as the host reference (a rounding difference in
		// x1 moves the bilinear depth at depth edges)
		#pragma OPENCL FP_CONTRACT OFF
		const float X0x = u * depth, X0y = v * depth, X0z = 1.f * depth;
		X1x = (view->R[0] * X0x + (view->R[1] * X0y + view->R[2] * X0z)) + view->t[0];
		X1y = (view->R[3] * X0x + (view->R[4] * X0y + view->R[5] * X0z)) + view->t[1];
		X1z = (view->R[6] * X0x + (view->R[7] * X0y + view->R[8] * X0z)) + view->t[2];
		const float invZ = div_cr(1.f, X1z);
		const float x1x = view->fx * (X1x * invZ) + view->cx, x1y = view->fy * (X1y * invZ) + view->cy;
		if (!(X1z > 0.f))
			return maxDist;
		#if GEGENPROBE_GEO
		const float texelOffset = 0.f;
		#else
		const float texelOffset = 0.5f;
		#endif
		depth1 = Bilinear(depths, view->depthLayer, view->width, view->height, x1x + texelOffset, x1y + texelOffset);
	}
	if (depth1 == 0.f)
		return maxDist;
	const float e = (depth1 - X1z) / depth1;
	const float zb = depth - e * view->C[2];
	if (!(zb > 0.f))
		return maxDist;
	const float k = e / zb;
	const float ddx = fx0 * k * (view->C[2] * u - view->C[0]);
	const float ddy = fy0 * k * (view->C[2] * v - view->C[1]);
	const float distSq = ddx * ddx + ddy * ddy;
	const float r = sqrt(distSq + sqrt(distSq) * 2.f);
	return r < maxDist ? r : maxDist;
}

// the reference ray frame at pixel (x, y): u, v and 1/fx, 1/fy, correctly rounded (first stage)
void RefRayFrame(__constant const View* ref, const int x, const int y, float* u, float* v, float* ifx, float* ify)
{
	#pragma OPENCL FP_CONTRACT OFF
	*u = div_cr((float)x - ref->cx, ref->fx);
	*v = div_cr((float)y - ref->cy, ref->fy);
	*ifx = div_cr(1.f, ref->fx);
	*ify = div_cr(1.f, ref->fy);
}


// K E R N E L S ///////////////////////////////////////////////////

// a plane hypothesis at a reference pixel, scored by ScoreSamples
typedef struct {
	int x, y;
	float plane[4]; // normal (reference camera frame), depth at the pixel
	float lowDepth; // depth prior, <= 0 none
	uint kind; // the sample's category, not used here
} Hypothesis;

// test kernel: scores each hypothesis against every neighbor view (views[1..nViews-1]), so that the
// scoring above can be checked against a host reference; writes
// out[(h*(nViews-1) + i-1)*2 + {0: photometric cost, 1: geometric weight}]
__kernel void ScoreSamples(__constant const View* views, const int nViews, __read_only image2d_array_t images,
	__read_only image2d_array_t depths, __global const Hypothesis* hyps, const int nHyps, __global float* out)
{
	const int h = get_global_id(0);
	if (h >= nHyps)
		return;
	const Hypothesis hyp = hyps[h];
	__constant const View* ref = views;
	float u, v, ifx, ify;
	RefRayFrame(ref, hyp.x, hyp.y, &u, &v, &ifx, &ify);
	RefPatchCache cache;
	ComputeRefPatchCache(images, ref->imageLayer, ref->width, ref->height, hyp.x, hyp.y, &cache);
	const float4 plane = (float4)(hyp.plane[0], hyp.plane[1], hyp.plane[2], hyp.plane[3]);
	__global float* o = out + (size_t)h * (nViews - 1) * 2;
	for (int i = 1; i < nViews; ++i) {
		o[(i - 1) * 2] = ScorePlane(&cache, ifx, ify, u, v, views + i, images, plane, hyp.lowDepth);
		o[(i - 1) * 2 + 1] = GeometricConsistencyWeight(ref->fx, ref->fy, u, v, views + i, depths, plane.w);
	}
}


#ifdef NUM_VIEWS

// P A T C H M A T C H /////////////////////////////////////////////

// the parameters of a pyramid level (PatchMatchCUDA Params; the image size is the reference view's)
typedef struct {
	float fDepthMin, fDepthMax;
	int nInitTopK; // the number of best views averaged by InitializeScore, in [1, NUM_VIEWS]
	int bLowResProcessed; // lowDepths holds the depths of the previous level (the prior)
	float fThresholdKeepCost; // FilterPlanes: planes with a cost from here up are dropped
} Params;

// the random state of a pixel, as curand_init(1234, y, x) of the CUDA kernel is seeded in the Metal one
inline uint RandInit(const int x, const int y)
{
	return (uint)x * 1973u + (uint)y * 9277u + (1234u + GEGENPROBE_RNG);
}

// the next uniform number in [0,1) (curand_uniform: (0,1]), 24 bits, so exact in float
inline float RandUniform(uint* state)
{
	const uint s = *state * 747796405u + 2891336453u;
	*state = s;
	const uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
	return (float)(((w >> 22u) ^ w) & 0x00FFFFFFu) * 5.9604644775390625e-8f; // 2^-24
}

// sqrt(x) correctly rounded for x > 0 (the device's sqrt may be 1 ulp off): one Newton step on the exact
// residual
inline float sqrt_cr(const float x)
{
	const float s = sqrt(x);
	const float r = fma(-s, s, x);
	return fma(r, 0.5f / s, s);
}

// n^T*ray of a normal and the viewing ray (u, v, 1) of the pixel, summed as the host's Eigen dot product
inline float DotRay(const float3 n, const float u, const float v)
{
	#pragma OPENCL FP_CONTRACT OFF
	return n.x * u + (n.y * v + n.z);
}

// GenerateRandomUnitVector: Marsaglia's method on the unit sphere
float3 RandomUnitVector(uint* rs)
{
	#pragma OPENCL FP_CONTRACT OFF
	float q1, q2, s;
	do {
		q1 = 2.f * RandUniform(rs) - 1.f;
		q2 = 2.f * RandUniform(rs) - 1.f;
		s = q1 * q1 + q2 * q2;
	} while (s >= 1.f);
	const float sq = sqrt_cr(1.f - s);
	return (float3)(2.f * q1 * sq, 2.f * q2 * sq, 1.f - 2.f * s);
}

// GenerateRandomNormal: a random normal facing the camera along the viewing ray (u, v, 1)
float3 RandomNormal(const float u, const float v, uint* rs)
{
	const float3 n = RandomUnitVector(rs);
	return DotRay(n, u, v) > 0.f ? -n : n;
}

// MultiViewScorePlane (pinhole views): the cost of the plane against every neighbor view, plus 0.1 times
// the geometric consistency weight if GEOM
void MultiViewScorePlane(const RefPatchCache* cache, const float ifx, const float ify, const float u, const float v,
	__constant const View* views, __read_only image2d_array_t images, __read_only image2d_array_t depths,
	const float4 plane, const float lowDepth, float* costVector)
{
	#pragma OPENCL FP_CONTRACT OFF
	for (int i = 0; i < NUM_VIEWS; ++i)
		costVector[i] = ScorePlane(cache, ifx, ify, u, v, views + 1 + i, images, plane, lowDepth);
	#if GEOM
	for (int i = 0; i < NUM_VIEWS; ++i)
		costVector[i] += 0.1f * GeometricConsistencyWeight(views->fx, views->fy, u, v, views + 1 + i, depths, plane.w);
	#endif
}


// K E R N E L S ///////////////////////////////////////////////////

// InitializeScore: one work-item per pixel of the rows y0 + get_global_id(1); a plane without depth gets a
// random one (depth uniform in the depth range), a plane facing away from the camera a random normal; the
// cost is the mean of the nInitTopK best views, selectedViews the views not worse than the nInitTopK-th
__kernel void InitializeScore(__constant const View* views, __constant const Params* params,
	__read_only image2d_array_t images, __read_only image2d_array_t depths, __global float4* planes,
	__global const float* lowDepths, __global float* costs, __global uint* randStates, __global uint* selectedViews,
	const int y0)
{
	#pragma OPENCL FP_CONTRACT OFF
	__constant const View* ref = views;
	const int x = get_global_id(0), y = y0 + (int)get_global_id(1);
	if (x >= ref->width || y >= ref->height)
		return;
	const int idx = y * ref->width + x;
	const float lowDepth = params->bLowResProcessed ? lowDepths[idx] : 0.f;
	RefPatchCache cache;
	ComputeRefPatchCache(images, ref->imageLayer, ref->width, ref->height, x, y, &cache);
	float u, v, ifx, ify;
	RefRayFrame(ref, x, y, &u, &v, &ifx, &ify);
	uint rs = RandInit(x, y);
	float4 plane = planes[idx];
	if (plane.w <= 0.f) {
		plane.xyz = RandomNormal(u, v, &rs);
		plane.w = RandUniform(&rs) * (params->fDepthMax - params->fDepthMin) + params->fDepthMin;
	} else if (DotRay(plane.xyz, u, v) >= 0.f) {
		plane.xyz = RandomNormal(u, v, &rs);
	}
	float costVector[NUM_VIEWS];
	MultiViewScorePlane(&cache, ifx, ify, u, v, views, images, depths, plane, lowDepth, costVector);
	// the costs in ascending order (a bubble sort of fixed length, so that every index is a constant)
	float sorted[NUM_VIEWS];
	for (int i = 0; i < NUM_VIEWS; ++i)
		sorted[i] = costVector[i];
	for (int n = NUM_VIEWS - 1; n > 0; --n) {
		for (int i = 0; i < n; ++i) {
			const float a = sorted[i], b = sorted[i + 1];
			sorted[i] = a > b ? b : a;
			sorted[i + 1] = a > b ? a : b;
		}
	}
	const int nInitTopK = params->nInitTopK;
	float cost = 0.f, costThreshold = 0.f;
	for (int i = 0; i < NUM_VIEWS; ++i) {
		if (i < nInitTopK)
			cost += sorted[i];
		if (i == nInitTopK - 1)
			costThreshold = sorted[i];
	}
	uint selectedView = 0;
	for (int i = 0; i < NUM_VIEWS; ++i)
		if (costVector[i] <= costThreshold)
			selectedView |= 1u << i;
	planes[idx] = plane;
	costs[idx] = div_cr(cost, (float)nInitTopK);
	randStates[idx] = rs;
	selectedViews[idx] = selectedView;
}

// FilterPlanes: one work-item per pixel of the rows y0 + get_global_id(1); drops the planes without depth
// or with a cost from fThresholdKeepCost up (the cost itself stays, as in CUDA)
__kernel void FilterPlanes(__constant const View* views, __constant const Params* params, __global float4* planes,
	__global const float* costs, __global uint* selectedViews, const int y0)
{
	const int x = get_global_id(0), y = y0 + (int)get_global_id(1);
	if (x >= views->width || y >= views->height)
		return;
	const int idx = y * views->width + x;
	#if GEGENPROBE_FILTER
	if (planes[idx].w <= 0.f) {
	#else
	if (planes[idx].w <= 0.f || costs[idx] >= params->fThresholdKeepCost) {
	#endif
		planes[idx] = (float4)(0.f);
		selectedViews[idx] = 0;
	}
}

#endif // NUM_VIEWS
