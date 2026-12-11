/*
* PatchMatchCL.h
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

/*
* OpenCL compute backend for PatchMatch dense densification, for GPUs without CUDA
* (ex. AMD on Linux through Mesa rusticl: RUSTICL_ENABLE=radeonsi).
* Mirrors the public interface of MVS::CUDA::PatchMatch and MVS::METAL::PatchMatch,
* so SceneDensify can drive it through the same call shape.
*
* Pure-C++ PIMPL header: no OpenCL types leak here. The kernels live in PatchMatchCL.cl,
* embedded into the library at configure time and compiled at runtime by the driver.
*/

#ifndef _MVS_PATCHMATCHCL_H_
#define _MVS_PATCHMATCHCL_H_

#ifdef _USE_OPENCL

#include "SceneDensify.h"

namespace MVS {

namespace CL {

// returns true if an OpenCL GPU device matches the requested device (SEACAVE::CUDA::desiredDeviceIDs:
// -1 the best GPU, >=0 its index among the GPUs of all platforms, -2/cpu none)
MVS_API bool IsDeviceAvailable();

class MVS_API PatchMatch {
public:
	struct Params {
		int   nNumViews = 5;
		int   nEstimationIters = 3;
		float fDepthMin = 0.f;
		float fDepthMax = 100.f;
		int   nInitTopK = 3;
		bool  bGeomConsistency = false;
		bool  bLowResProcessed = false;
		float fThresholdKeepCost = 0;
	};

	PatchMatch();
	~PatchMatch();

	// returns true if an OpenCL device was found and the kernels were built
	bool IsValid() const;

	void Init(bool bGeomConsistency);
	void Release();

	// estimates the depth-map of the reference (the first view) as the CUDA backend does (pyramid of
	// nSubResolutionLevels, InitializeScore, nEstimationIters red-black iterations, FilterPlanes);
	// returns false, before touching depthData, if this backend cannot estimate it (a spherical view,
	// images beyond the device limits), so the caller estimates it on the CPU
	bool EstimateDepthMap(const PlatformArr&, DepthData&);

	Params params;

private:
	struct Impl;
	Impl* impl;
};

} // namespace CL

} // namespace MVS

#endif // _USE_OPENCL

#endif // _MVS_PATCHMATCHCL_H_
