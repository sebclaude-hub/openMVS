/*
* PatchMatchCL.cpp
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

#include "Common.h"
#include "PatchMatchCL.h"
#include "DepthMap.h"

#ifdef _USE_OPENCL

// the host API of OpenCL 1.2, the version of the kernel language too
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

#include "PatchMatchCL_cl.h" // kPatchMatchCL: the embedded PatchMatchCL.cl

using namespace MVS;


// D E F I N E S ///////////////////////////////////////////////////

// options every program of PatchMatchCL.cl is built with
#define PATCHMATCHCL_BUILD_OPTIONS "-cl-std=CL1.2"


// S T R U C T S ///////////////////////////////////////////////////

namespace {

String DeviceInfoString(cl_device_id device, cl_device_info param)
{
	size_t len = 0;
	if (clGetDeviceInfo(device, param, 0, NULL, &len) != CL_SUCCESS || len == 0)
		return String();
	std::string value(len, '\0');
	if (clGetDeviceInfo(device, param, len, &value[0], NULL) != CL_SUCCESS)
		return String();
	value.resize(strlen(value.c_str()));
	value.erase(value.find_last_not_of(' ') + 1); // ex. "OpenCL 3.1 "
	return String(value);
}

template <typename T>
T DeviceInfo(cl_device_id device, cl_device_info param)
{
	T value{};
	clGetDeviceInfo(device, param, sizeof(T), &value, NULL);
	return value;
}

// the GPU devices of all platforms, in platform order; only the devices that can build programs
std::vector<cl_device_id> ListGPUDevices()
{
	std::vector<cl_device_id> devices;
	cl_uint numPlatforms = 0;
	// no platform at all is an error code (CL_PLATFORM_NOT_FOUND_KHR) of the ICD loader, not an empty list
	if (clGetPlatformIDs(0, NULL, &numPlatforms) != CL_SUCCESS || numPlatforms == 0)
		return devices;
	std::vector<cl_platform_id> platforms(numPlatforms);
	if (clGetPlatformIDs(numPlatforms, platforms.data(), NULL) != CL_SUCCESS)
		return devices;
	for (cl_platform_id platform: platforms) {
		cl_uint numDevices = 0;
		if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, NULL, &numDevices) != CL_SUCCESS || numDevices == 0)
			continue;
		std::vector<cl_device_id> platformDevices(numDevices);
		if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, numDevices, platformDevices.data(), NULL) != CL_SUCCESS)
			continue;
		for (cl_device_id device: platformDevices)
			if (DeviceInfo<cl_bool>(device, CL_DEVICE_AVAILABLE) && DeviceInfo<cl_bool>(device, CL_DEVICE_COMPILER_AVAILABLE))
				devices.push_back(device);
	}
	return devices;
}

// the device requested by SEACAVE::CUDA::desiredDeviceIDs (shared by all GPU backends, set by --gpu-device):
// -1 the GPU with the most compute units times clock (as CUDA picks its best device), >=0 the first
// listed index into ListGPUDevices(), a CPU sentinel none; NULL if there is no such device
cl_device_id SelectDevice()
{
	const String& deviceIDs = SEACAVE::CUDA::desiredDeviceIDs;
	if (SEACAVE::CUDA::isCpuRequested(deviceIDs))
		return NULL;
	const std::vector<cl_device_id> devices(ListGPUDevices());
	if (devices.empty())
		return NULL;
	const int deviceID = std::atoi(deviceIDs.c_str());
	if (deviceID >= 0) {
		if (deviceIDs.find(',') != String::npos)
			DEBUG("OpenCL: only the first of the GPU devices '%s' is used", deviceIDs.c_str());
		if ((size_t)deviceID >= devices.size()) {
			VERBOSE("error: OpenCL GPU device %d requested, but only %u found", deviceID, (unsigned)devices.size());
			return NULL;
		}
		return devices[deviceID];
	}
	cl_device_id best = NULL;
	uint64_t bestScore = 0;
	for (cl_device_id device: devices) {
		const uint64_t score = (uint64_t)DeviceInfo<cl_uint>(device, CL_DEVICE_MAX_COMPUTE_UNITS) *
			std::max(DeviceInfo<cl_uint>(device, CL_DEVICE_MAX_CLOCK_FREQUENCY), 1u);
		if (best == NULL || score > bestScore) {
			best = device;
			bestScore = score;
		}
	}
	return best;
}

void LogNoDevice()
{
	if (SEACAVE::CUDA::isCpuRequested(SEACAVE::CUDA::desiredDeviceIDs))
		return;
	VERBOSE("OpenCL: no GPU device found; with Mesa rusticl enable the driver, ex. RUSTICL_ENABLE=radeonsi");
}

} // namespace

struct CL::PatchMatch::Impl {
	cl_device_id device = NULL;
	cl_context context = NULL;
	cl_command_queue queue = NULL;
	cl_program program = NULL;
	bool valid = false;

	Impl() {
		device = SelectDevice();
		if (device == NULL) {
			LogNoDevice();
			return;
		}
		cl_int err;
		context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
		if (err != CL_SUCCESS) {
			VERBOSE("error: OpenCL context not created (%d)", err);
			return;
		}
		queue = clCreateCommandQueue(context, device, 0, &err);
		if (err != CL_SUCCESS) {
			VERBOSE("error: OpenCL command queue not created (%d)", err);
			return;
		}
		if (!BuildProgram())
			return;
		valid = true;
	}
	~Impl() {
		if (program)
			clReleaseProgram(program);
		if (queue)
			clReleaseCommandQueue(queue);
		if (context)
			clReleaseContext(context);
	}

	// build the embedded kernels for the device; the build log is reported on failure
	bool BuildProgram() {
		TIMER_START();
		const char* src = kPatchMatchCL;
		cl_int err;
		program = clCreateProgramWithSource(context, 1, &src, NULL, &err);
		if (err != CL_SUCCESS) {
			VERBOSE("error: OpenCL program not created (%d)", err);
			return false;
		}
		err = clBuildProgram(program, 1, &device, PATCHMATCHCL_BUILD_OPTIONS, NULL, NULL);
		if (err != CL_SUCCESS) {
			size_t len = 0;
			clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &len);
			std::string log(len, '\0');
			if (len)
				clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, len, &log[0], NULL);
			VERBOSE("error: the OpenCL PatchMatch kernels do not build (%d):\n%s", err, log.c_str());
			return false;
		}
		VERBOSE("OpenCL device: %s (%s, %u compute units, %u MiB); kernels built in %.0f ms",
			DeviceInfoString(device, CL_DEVICE_NAME).c_str(), DeviceInfoString(device, CL_DEVICE_VERSION).c_str(),
			DeviceInfo<cl_uint>(device, CL_DEVICE_MAX_COMPUTE_UNITS),
			(unsigned)(DeviceInfo<cl_ulong>(device, CL_DEVICE_GLOBAL_MEM_SIZE) >> 20),
			(double)TIMER_GET());
		return true;
	}
};


bool CL::IsDeviceAvailable()
{
	return SelectDevice() != NULL;
}

CL::PatchMatch::PatchMatch()
	:
	impl(new Impl)
{
}

CL::PatchMatch::~PatchMatch()
{
	Release();
	delete impl;
}

bool CL::PatchMatch::IsValid() const
{
	return impl->valid;
}

void CL::PatchMatch::Init(bool bGeomConsistency)
{
	if (bGeomConsistency) {
		params.bGeomConsistency = true;
		params.nEstimationIters = 1;
	} else {
		params.bGeomConsistency = false;
		params.nEstimationIters = OPTDENSE::nEstimationIters;
	}
}

void CL::PatchMatch::Release()
{
	// nothing yet: the per-depth-map device buffers come with EstimateDepthMap
}
/*----------------------------------------------------------------*/

#endif // _USE_OPENCL
