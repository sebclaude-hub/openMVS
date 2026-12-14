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
#include <CL/cl_ext.h> // cl_khr_pci_bus_info

#include "PatchMatchCL_cl.h" // kPatchMatchCL: the embedded PatchMatchCL.cl
#include "ConfidenceCL_cl.h" // kConfidenceCL: the embedded ConfidenceCL.cl

#include <deque>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>

using namespace MVS;


// D E F I N E S ///////////////////////////////////////////////////

// options every program of PatchMatchCL.cl is built with
#define PATCHMATCHCL_BUILD_OPTIONS "-cl-std=CL1.2"

// the work-group of every kernel: 8x8 work-items (one wavefront on AMD GCN); a square block of pixels
// reads a smaller area of the neighbor images than a row of 64 (ProcessPixel on a Radeon 550X: -18..-22%
// against 64x1); the bands are a multiple of its height, except the last one
#define PATCHMATCHCL_GROUP_X 8
#define PATCHMATCHCL_GROUP_Y 8

// the row bands of a pass (entwurf 9.5): each band is its own submission, so that no submission
// comes near the GPU watchdog (2 s on amdgpu); the band height follows the measured time of the
// ProcessPixel bands towards the target. The cost of a row varies with the image content (on pipes
// up to 2.5x between the top and the bottom rows), so from the second half-iteration of a pyramid
// level on, the measured cost per block of rows of the previous half-iteration predicts the bands
// (on pipes within 6% for 99% of the bands); in the first half-iteration the band follows the cost
// per pixel of the last measured band (two bands back, as two are queued), per program (the cost
// grows with the views) and reference width (the cost per pixel grows with the image size: caches),
// shrinking at once and growing by at most a quarter per band; half the target there cost 0.6% on
// pipes (not at the band ends on the GPU: ~0.06 ms each, the bands of the workers do not overlap,
// so a larger target would not pay either). The first bands of a level would so follow the cost of the
// previous image, while a whole half-iteration now takes only one or two bands (pipes: up to 280 ms);
// instead they follow the time InitializeScore took on this image, times the largest ratio of the
// first half-iteration to it seen so far at this reference width by any worker (pipes: 6.4..8.9, the
// same for the photometric and the geometric pass). The first band of a program covers
// PATCHMATCHCL_BAND_FIRST_PIXELS*5/NUM_VIEWS pixels of the reference (~200 ms for 5 views with
// geometric consistency at a width of 2560 on a Radeon 550X at 25 W, before the hardware filtering)
#define PATCHMATCHCL_BAND_TARGET_MS 200.0
#define PATCHMATCHCL_BAND_FIRST_PIXELS (128*2560)
#define PATCHMATCHCL_BAND_GROWTH 1.25
#define PATCHMATCHCL_BAND_MIN_ROWS 16 // a multiple of PATCHMATCHCL_GROUP_Y

// an OpenCL call that fails leaves the device state unknown: report it and stop, as the CUDA backend does
#define CL_CHECK(call) CheckCL((call), #call, __FILE__, __LINE__)

#pragma push_macro("VERBOSE")
#undef VERBOSE
#define VERBOSE(...) LOG(lt, __VA_ARGS__)
DEFINE_LOG_NAME(lt, _T("PtchMtch"));


// S T R U C T S ///////////////////////////////////////////////////

namespace {

void CheckCL(cl_int err, const char* call, const char* file, int line)
{
	if (err == CL_SUCCESS)
		return;
	VERBOSE("OpenCL error at %s:%d: %s (code %d)", file, line, call, err);
	ASSERT("OpenCLError" == NULL);
	exit(EXIT_FAILURE);
}

// the kernels' View (PatchMatchCL.cl): a view relative to the reference
struct ClView {
	float fx, fy, cx, cy;
	float R[9];
	float t[3];
	float C[3];
	int32_t width, height;
	uint32_t imageLayer, depthLayer;
};
static_assert(sizeof(ClView) == 92, "layout of the View of PatchMatchCL.cl");
#define NO_LAYER 0xffffffffu

// the kernels' Params (PatchMatchCL.cl)
struct ClParams {
	float fDepthMin, fDepthMax;
	int32_t nInitTopK, bLowResProcessed;
	float fThresholdKeepCost;
};
static_assert(sizeof(ClParams) == 20, "layout of the Params of PatchMatchCL.cl");

// the kernels' ConfParams (ConfidenceCL.cl), passed by value
struct ClConfParams {
	float fx, fy, cx, cy;
	float invFx, invFy;
	int32_t width, height;
	int32_t hasNormal, confFromCost, hasKeep;
	float s, tau, kPrior, w0, confFloor;
	float minConfidence, thDepth;
	float lambdaViol, violMargin;
	float epsConf;
};
static_assert(sizeof(ClConfParams) == 84, "layout of the ConfParams of ConfidenceCL.cl");
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#error "the ignore mask (BitMatrix) is uploaded as the 32-bit words of a little-endian host"
#endif

// the kernels' ConfNeighbor (ConfidenceCL.cl), passed by value
struct ClConfNeighbor {
	float A[9], b[3], Rrel[9], cn[3];
	int32_t width, height;
	int32_t hasConf, hasNormal;
};
static_assert(sizeof(ClConfNeighbor) == 112, "layout of the ConfNeighbor of ConfidenceCL.cl");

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

// the device with its context, shared by the PatchMatch instances (the workers) alive at a time, while each
// worker owns its queue, its programs and kernel objects and its buffers.
// Programs are not shared between workers: rusticl shares the compute state of a kernel build (a program) between
// all queues, each queue has its own radeonsi context with its own scratch buffer, and on GPUs before GFX11
// (Polaris) radeonsi patches the scratch address into the shader binary. A kernel with scratch (ProcessPixel) used
// by several queues is then re-uploaded at every switch between them, and si_launch_grid reads the shader buffer
// outside the lock of that re-upload: a rare SIGSEGV in si_launch_grid (Mesa 26.2, reproducer
// probe/cl/scratch_race.cpp of the project, Aufgabe 32). With one program per worker each compute state is bound
// by one queue only and uploaded once; the builds come from the shader cache (~50 ms each).
struct SharedDevice {
	cl_device_id device = NULL;
	cl_context context = NULL;
	cl_program program = NULL; // without NUM_VIEWS: only ScoreSamples, the check that the kernels build
	bool valid = false;
	// device limits
	cl_ulong maxAlloc = 0;
	size_t maxImageWidth = 0, maxImageHeight = 0, maxImageLayers = 0;
	std::mutex mutex;
	// the row bands (under mutex): by reference width, the largest ratio of the time of the first
	// half-iteration of a level to that of its InitializeScore seen by any worker
	std::map<int, double> firstPerInit;

	explicit SharedDevice(cl_device_id _device) : device(_device) {
		ASSERT(device != NULL);
		cl_int err;
		context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
		if (err != CL_SUCCESS) {
			VERBOSE("error: OpenCL context not created (%d)", err);
			return;
		}
		maxAlloc = DeviceInfo<cl_ulong>(device, CL_DEVICE_MAX_MEM_ALLOC_SIZE);
		maxImageWidth = DeviceInfo<size_t>(device, CL_DEVICE_IMAGE2D_MAX_WIDTH);
		maxImageHeight = DeviceInfo<size_t>(device, CL_DEVICE_IMAGE2D_MAX_HEIGHT);
		maxImageLayers = DeviceInfo<size_t>(device, CL_DEVICE_IMAGE_MAX_ARRAY_SIZE);
		if (!DeviceInfo<cl_bool>(device, CL_DEVICE_IMAGE_SUPPORT)) {
			VERBOSE("error: the OpenCL device has no image support");
			return;
		}
		program = BuildProgram(PATCHMATCHCL_BUILD_OPTIONS, kPatchMatchCL);
		if (program == NULL)
			return;
		valid = true;
	}
	~SharedDevice() {
		if (program)
			clReleaseProgram(program);
		if (context)
			clReleaseContext(context);
	}

	// build embedded kernels (src) with the given options; the build log is reported on failure
	cl_program BuildProgram(std::string options, const char* src) {
		TIMER_START();
		// for measurements only: extra build options of the kernels (ex. -DHW_FILTER=0, see PatchMatchCL.cl)
		if (const char* const extra = getenv("OPENMVS_OPENCL_BUILD_OPTIONS")) {
			options += ' ';
			options += extra;
			if (program == NULL)
				VERBOSE("OpenCL: extra kernel build options '%s' set by OPENMVS_OPENCL_BUILD_OPTIONS", extra);
		}
		cl_int err;
		cl_program prog = clCreateProgramWithSource(context, 1, &src, NULL, &err);
		if (err != CL_SUCCESS) {
			VERBOSE("error: OpenCL program not created (%d)", err);
			return NULL;
		}
		err = clBuildProgram(prog, 1, &device, options.c_str(), NULL, NULL);
		if (err != CL_SUCCESS) {
			size_t len = 0;
			clGetProgramBuildInfo(prog, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &len);
			std::string log(len, '\0');
			if (len)
				clGetProgramBuildInfo(prog, device, CL_PROGRAM_BUILD_LOG, len, &log[0], NULL);
			VERBOSE("error: the OpenCL %s kernels do not build (%d, options '%s'):\n%s", src == kConfidenceCL ? "confidence" : "PatchMatch", err, options.c_str(), log.c_str());
			clReleaseProgram(prog);
			return NULL;
		}
		if (program == NULL) // the first program: report the device
			VERBOSE("OpenCL device: %s (%s, %u compute units, %u MiB); kernels built in %.0f ms",
				DeviceInfoString(device, CL_DEVICE_NAME).c_str(), DeviceInfoString(device, CL_DEVICE_VERSION).c_str(),
				DeviceInfo<cl_uint>(device, CL_DEVICE_MAX_COMPUTE_UNITS),
				(unsigned)(DeviceInfo<cl_ulong>(device, CL_DEVICE_GLOBAL_MEM_SIZE) >> 20),
				(double)TIMER_GET());
		return prog;
	}

	// a worker's program of the kernels for numViews neighbor views (see above why per worker)
	cl_program BuildPatchMatchProgram(int numViews, bool bGeom) {
		TIMER_START();
		const std::string options = String::FormatString("%s -DNUM_VIEWS=%d -DGEOM=%d", PATCHMATCHCL_BUILD_OPTIONS, numViews, bGeom ? 1 : 0);
		const cl_program prog = BuildProgram(options, kPatchMatchCL);
		if (prog == NULL)
			exit(EXIT_FAILURE); // the program without NUM_VIEWS built, so this is a defect of the kernels
		VERBOSE("OpenCL PatchMatch program for %d views%s built in %.0f ms",
			numViews, bGeom ? " with geometric consistency" : "", (double)TIMER_GET());
		return prog;
	}
	// a worker's program of the confidence kernels; NULL if it does not build
	cl_program BuildConfidenceProgram() {
		TIMER_START();
		const cl_program prog = BuildProgram(PATCHMATCHCL_BUILD_OPTIONS, kConfidenceCL);
		if (prog)
			VERBOSE("OpenCL confidence program built in %.0f ms", (double)TIMER_GET());
		return prog;
	}
	typedef std::lock_guard<std::mutex> Lock;
};

// the shared device of the requested GPU, created by the first instance and released with the last one
std::shared_ptr<SharedDevice> AcquireSharedDevice()
{
	static std::mutex mutex;
	static std::weak_ptr<SharedDevice> current;
	const cl_device_id device = SelectDevice();
	if (device == NULL) {
		LogNoDevice();
		return nullptr;
	}
	std::lock_guard<std::mutex> l(mutex);
	std::shared_ptr<SharedDevice> shared(current.lock());
	if (shared && shared->device == device)
		return shared;
	shared = std::make_shared<SharedDevice>(device);
	if (shared->valid)
		current = shared;
	return shared;
}

} // namespace

struct CL::PatchMatch::Impl {
	// this worker's program and its kernels, for a number of neighbor views and the geometric consistency
	struct Program {
		cl_program program = NULL;
		cl_kernel initializeScore = NULL, processPixel = NULL, filterPlanes = NULL, upscalePlanes = NULL;
		bool firstLaunch[3] = {true, true, true}; // the first launch of each kernel is timed (lazy compilation)
		std::map<int, double> bandPixels; // by reference width: pixels of the reference per band
		int numViews = 0;
		// the band state of a reference width
		double& BandPixels(int width) {
			const auto it = bandPixels.find(width);
			if (it != bandPixels.end())
				return it->second;
			return bandPixels.emplace(width, (double)PATCHMATCHCL_BAND_FIRST_PIXELS * 5 / numViews).first->second;
		}
	};

	std::shared_ptr<SharedDevice> shared;
	cl_command_queue queue = NULL;
	std::map<std::pair<int,int>, Program> programs; // by (NUM_VIEWS, GEOM)
	bool valid = false;

	// the device buffers, reserved for the largest depth-map and kept until destruction: rusticl/radeonsi
	// return the memory of released buffers only lazily, so re-creating them per pass or growing them
	// leaves the old ones resident (entwurf 9.6)
	cl_mem images = NULL, depths = NULL; // image2d_array_t: one layer per view, per neighbor depth-map
	int imagesW = 0, imagesH = 0, imagesLayers = 0;
	int depthsW = 0, depthsH = 0, depthsLayers = 0;
	cl_mem views = NULL, kernelParams = NULL;
	cl_mem planes = NULL, costs = NULL, randStates = NULL, selectedViews = NULL, lowDepths = NULL;
	size_t area = 0; // the pixels the per-pixel buffers hold
	size_t costsBytes = 0; // the size of the costs buffer: it also holds the planes of a sub-resolution (UpscalePlanes)
	cl_mem indexMaps = NULL; // UpscalePlanes: the source column of each column, then the source row of each row
	size_t indexMapsSize = 0; // the indices it holds
	std::vector<cl_float4> hostPlanes;
	bool reserved = false; // Reserve() was called: growing beyond it is reported
	// the confidence recalibration (ConfidenceCL.cl): its kernels, and its buffers reserved with the others:
	// K, Pconf, V and the prior of each reference pixel, the ignore mask of the reference (a bit per pixel),
	// and the depth and the normals (x,y,z per pixel) followed by the confidences of one neighbor at a time (at
	// most as large as the largest reference), written straight from its maps
	cl_program confProgram = NULL;
	bool confProgramFailed = false; // its build failed: not retried
	cl_kernel confPrior = NULL, confSweep = NULL, confPosterior = NULL;
	cl_mem confState = NULL, confKeep = NULL, confNbDepths = NULL, confNbNormalsConfs = NULL;
	size_t confArea = 0; // the pixels these buffers hold
	std::vector<cl_event> confEvents; // the kernels of the recalibration in flight
	cl_event confRead = NULL; // its read-back
	double longestConfKernelMs = 0; // since the last Release()
	unsigned numConfMaps = 0;
	// held by an estimation; the recalibration only runs on an idle instance
	std::mutex busy;

	// the row bands
	double longestBandMs = 0; // since the last Release()
	double longestBandMsDepthMap = 0;
	unsigned numDepthMaps = 0;

	Impl() {
		shared = AcquireSharedDevice();
		if (!shared || !shared->valid)
			return;
		// profiling: the band heights follow the measured kernel time
		cl_int err;
		queue = clCreateCommandQueue(shared->context, shared->device, CL_QUEUE_PROFILING_ENABLE, &err);
		if (err != CL_SUCCESS) {
			VERBOSE("error: OpenCL command queue not created (%d)", err);
			return;
		}
		valid = true;
	}
	~Impl() {
		ReleaseBuffers();
		for (auto& p: programs) {
			for (cl_kernel k: {p.second.initializeScore, p.second.processPixel, p.second.filterPlanes, p.second.upscalePlanes})
				if (k)
					clReleaseKernel(k);
			if (p.second.program)
				clReleaseProgram(p.second.program);
		}
		for (cl_kernel k: {confPrior, confSweep, confPosterior})
			if (k)
				clReleaseKernel(k);
		if (confProgram)
			clReleaseProgram(confProgram);
		if (queue)
			clReleaseCommandQueue(queue);
	}

	// this worker's kernels of the program for numViews neighbor views
	Program& GetProgram(int numViews, bool bGeom) {
		const auto key = std::make_pair(numViews, bGeom ? 1 : 0);
		auto it = programs.find(key);
		if (it != programs.end())
			return it->second;
		Program p;
		p.program = shared->BuildPatchMatchProgram(numViews, bGeom);
		const cl_program program = p.program;
		p.numViews = numViews;
		cl_int err;
		p.initializeScore = clCreateKernel(program, "InitializeScore", &err); CL_CHECK(err);
		p.processPixel = clCreateKernel(program, "ProcessPixel", &err); CL_CHECK(err);
		p.filterPlanes = clCreateKernel(program, "FilterPlanes", &err); CL_CHECK(err);
		p.upscalePlanes = clCreateKernel(program, "UpscalePlanes", &err); CL_CHECK(err);
		return programs.emplace(key, p).first->second;
	}

	void ReleaseBuffers() {
		for (cl_mem* m: {&images, &depths, &views, &kernelParams, &planes, &costs, &randStates, &selectedViews, &lowDepths, &indexMaps,
				&confState, &confKeep, &confNbDepths, &confNbNormalsConfs}) {
			if (*m)
				clReleaseMemObject(*m);
			*m = NULL;
		}
		imagesW = imagesH = imagesLayers = 0;
		depthsW = depthsH = depthsLayers = 0;
		area = costsBytes = confArea = 0;
		indexMapsSize = 0;
		hostPlanes = std::vector<cl_float4>();
	}

	cl_mem CreateImageArray(int width, int height, int layers) {
		const cl_image_format format = {CL_R, CL_FLOAT};
		cl_image_desc desc;
		memset(&desc, 0, sizeof(desc));
		desc.image_type = CL_MEM_OBJECT_IMAGE2D_ARRAY;
		desc.image_width = (size_t)width;
		desc.image_height = (size_t)height;
		desc.image_array_size = (size_t)layers;
		cl_int err;
		cl_mem m = clCreateImage(shared->context, CL_MEM_READ_ONLY, &format, &desc, NULL, &err);
		CL_CHECK(err);
		return m;
	}
	cl_mem CreateBuffer(cl_mem_flags flags, size_t size) {
		cl_int err;
		cl_mem m = clCreateBuffer(shared->context, flags, size, NULL, &err);
		CL_CHECK(err);
		return m;
	}

	// whether an image array of the given size fits the device limits (one allocation each)
	bool FitsImageArray(int width, int height, int layers) const {
		return (size_t)width <= shared->maxImageWidth && (size_t)height <= shared->maxImageHeight && (size_t)layers <= shared->maxImageLayers &&
			(cl_ulong)width * (cl_ulong)height * (cl_ulong)layers * sizeof(float) <= shared->maxAlloc;
	}

	// whether the per-pixel buffers of a reference of the given size fit the device limit (one allocation
	// each): the planes (16 B a pixel) are the largest, the costs buffer is at most as large (costsBytes)
	bool FitsReference(const cv::Size& size) const {
		return (cl_ulong)size.width * (cl_ulong)size.height * sizeof(cl_float4) <= shared->maxAlloc;
	}

	// grow the device buffers to hold the views of a level: every layer as large as the largest view,
	// the per-pixel buffers as large as the reference; growing beyond what Reserve() set is reported,
	// because the replaced buffers stay resident for a while (the driver frees them lazily)
	void Reserve(int layerW, int layerH, int numImages, bool bGeom, const cv::Size& sizeRef, bool bConfidence = false) {
		bool bGrown = false;
		if (images == NULL || layerW > imagesW || layerH > imagesH || numImages > imagesLayers) {
			if (images) {
				clReleaseMemObject(images);
				bGrown = true;
			}
			imagesW = MAXF(layerW, imagesW); imagesH = MAXF(layerH, imagesH); imagesLayers = MAXF(numImages, imagesLayers);
			images = CreateImageArray(imagesW, imagesH, imagesLayers);
		}
		// without geometric consistency a single texel stands for the never read depth-maps
		const int dW = bGeom ? layerW : 1, dH = bGeom ? layerH : 1, dLayers = bGeom ? MAXF(numImages - 1, 1) : 1;
		if (depths == NULL || dW > depthsW || dH > depthsH || dLayers > depthsLayers) {
			if (depths) {
				clReleaseMemObject(depths);
				bGrown = bGrown || depthsW > 1; // the single texel of the photometric passes is no reservation
			}
			depthsW = MAXF(dW, depthsW); depthsH = MAXF(dH, depthsH); depthsLayers = MAXF(dLayers, depthsLayers);
			depths = CreateImageArray(depthsW, depthsH, depthsLayers);
		}
		if (views == NULL) {
			views = CreateBuffer(CL_MEM_READ_ONLY, sizeof(ClView) * (OPTDENSE::MAX_ESTIMATION_NEIGHBORS + 1));
			kernelParams = CreateBuffer(CL_MEM_READ_ONLY, sizeof(ClParams));
		}
		const size_t areaRef = (size_t)sizeRef.area();
		if (areaRef > area) {
			for (cl_mem* m: {&planes, &costs, &randStates, &selectedViews, &lowDepths})
				if (*m) {
					clReleaseMemObject(*m);
					bGrown = true;
				}
			area = areaRef;
			planes = CreateBuffer(CL_MEM_READ_WRITE, sizeof(cl_float4) * area);
			// the planes of the half resolution, the largest sub-resolution, need a little more than a quarter of
			// the costs buffer when a side of the reference is odd: (w/2+1)*(h/2+1) bounds the rounded size
			costsBytes = MAXF(sizeof(float) * area, sizeof(cl_float4) * (size_t)(sizeRef.width/2 + 1) * (size_t)(sizeRef.height/2 + 1));
			costs = CreateBuffer(CL_MEM_READ_WRITE, costsBytes);
			randStates = CreateBuffer(CL_MEM_READ_WRITE, sizeof(uint32_t) * area);
			selectedViews = CreateBuffer(CL_MEM_READ_WRITE, sizeof(uint32_t) * area);
			lowDepths = CreateBuffer(CL_MEM_READ_WRITE, sizeof(float) * area); // UpscalePlanes writes it
			hostPlanes.resize(area);
		}
		if (bConfidence && areaRef > confArea) {
			for (cl_mem* m: {&confState, &confKeep, &confNbDepths, &confNbNormalsConfs})
				if (*m) {
					clReleaseMemObject(*m);
					bGrown = true;
				}
			confArea = areaRef;
			confState = CreateBuffer(CL_MEM_READ_WRITE, sizeof(cl_float4) * confArea);
			confKeep = CreateBuffer(CL_MEM_READ_ONLY, sizeof(uint32_t) * ((confArea + 31) / 32));
			confNbDepths = CreateBuffer(CL_MEM_READ_ONLY, sizeof(float) * confArea);
			confNbNormalsConfs = CreateBuffer(CL_MEM_READ_ONLY, 4 * sizeof(float) * confArea);
		}
		if (bGrown && reserved)
			VERBOSE("warning: OpenCL PatchMatch: device buffers grown beyond the reserved size (%dx%d, %d images, reference %dx%d)",
				layerW, layerH, numImages, sizeRef.width, sizeRef.height);
	}

	// write a float image into a layer of an image array (blocking: the source may be a temporary)
	void WriteLayer(cl_mem array, int layer, const cv::Mat1f& src) {
		ASSERT(src.type() == CV_32FC1);
		const size_t origin[3] = {0, 0, (size_t)layer};
		const size_t region[3] = {(size_t)src.cols, (size_t)src.rows, 1};
		CL_CHECK(clEnqueueWriteImage(queue, array, CL_TRUE, origin, region, src.step[0], 0, src.ptr<float>(), 0, NULL, NULL));
	}

	// the duration of a finished command in ms (profiling)
	static double EventMs(cl_event ev) {
		cl_ulong t0 = 0, t1 = 0;
		CL_CHECK(clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(t0), &t0, NULL));
		CL_CHECK(clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof(t1), &t1, NULL));
		return (double)(t1 - t0) * 1e-6;
	}

	// run a kernel over the rows of the reference in bands (entwurf 9.5); its last argument is the first
	// row of the band; rowItems work-items per row; rowCost (ProcessPixel): the band time steers the band
	// height; in: the cost in ms per block of PATCHMATCHCL_GROUP_Y rows of the previous pass (empty if
	// none), out: that of this pass; at most two bands are queued, the older one is awaited before the
	// next is sent; returns the time of the bands in ms
	double RunBands(cl_kernel kernel, cl_uint argY0, size_t rowItems, int width, int height, double& bandPixels, bool& firstLaunch, const char* name, std::vector<float>* rowCost = NULL) {
		const size_t local[2] = {PATCHMATCHCL_GROUP_X, PATCHMATCHCL_GROUP_Y};
		const size_t globalX = (rowItems + PATCHMATCHCL_GROUP_X - 1) / PATCHMATCHCL_GROUP_X * PATCHMATCHCL_GROUP_X;
		struct Band { cl_event ev; int rows; int y0; };
		std::deque<Band> inFlight;
		double totalMs = 0;
		const int numBlocks = (height + PATCHMATCHCL_GROUP_Y - 1) / PATCHMATCHCL_GROUP_Y;
		const std::vector<float> prevCost(rowCost && (int)rowCost->size() == numBlocks ? std::move(*rowCost) : std::vector<float>());
		if (rowCost)
			rowCost->assign(numBlocks, 0.f);
		const auto Finish = [&]() {
			const Band band = inFlight.front();
			inFlight.pop_front();
			CL_CHECK(clWaitForEvents(1, &band.ev));
			const double ms = EventMs(band.ev);
			CL_CHECK(clReleaseEvent(band.ev));
			totalMs += ms;
			longestBandMsDepthMap = MAXF(longestBandMsDepthMap, ms);
			if (rowCost && ms > 0) {
				// the pixels of a band of the target time, growing by at most PATCHMATCHCL_BAND_GROWTH beyond
				// the measured band (a band cut short by the image end does not shrink it)
				const double pixels = (double)band.rows * width;
				bandPixels = MINF(pixels * PATCHMATCHCL_BAND_TARGET_MS / ms, MAXF(bandPixels, PATCHMATCHCL_BAND_GROWTH * pixels));
				// the band time spread evenly over its blocks of rows
				const int b0 = band.y0 / PATCHMATCHCL_GROUP_Y, b1 = (band.y0 + band.rows + PATCHMATCHCL_GROUP_Y - 1) / PATCHMATCHCL_GROUP_Y;
				for (int b = b0; b < b1; ++b)
					(*rowCost)[b] = (float)(ms / (b1 - b0));
			}
		};
		int rows = 0;
		for (int y0 = 0; y0 < height; y0 += rows) {
			if (!prevCost.empty()) {
				// the blocks of rows whose cost in the previous pass adds up to the target
				const int b0 = y0 / PATCHMATCHCL_GROUP_Y;
				int b = b0;
				for (double ms = 0; b < numBlocks && (b - b0 < PATCHMATCHCL_BAND_MIN_ROWS / PATCHMATCHCL_GROUP_Y || ms + prevCost[b] <= PATCHMATCHCL_BAND_TARGET_MS); ++b)
					ms += prevCost[b];
				rows = MINF((b - b0) * PATCHMATCHCL_GROUP_Y, height - y0);
			} else {
				rows = MINF(MAXF((int)(bandPixels / width) / PATCHMATCHCL_GROUP_Y * PATCHMATCHCL_GROUP_Y, PATCHMATCHCL_BAND_MIN_ROWS), height - y0);
			}
			// the last band rounded up to whole work-groups: the kernels skip the rows beyond the image
			const size_t global[2] = {globalX, ((size_t)rows + PATCHMATCHCL_GROUP_Y - 1) / PATCHMATCHCL_GROUP_Y * PATCHMATCHCL_GROUP_Y};
			CL_CHECK(clSetKernelArg(kernel, argY0, sizeof(cl_int), &y0));
			Band band;
			band.rows = rows; band.y0 = y0;
			Timer::SysType tLaunch = 0;
			if (firstLaunch)
				tLaunch = Timer::GetSysTime();
			CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 2, NULL, global, local, 0, NULL, &band.ev));
			CL_CHECK(clFlush(queue));
			if (firstLaunch) {
				// the driver may compile the kernel only now: the wall time of the first band beyond its run
				CL_CHECK(clWaitForEvents(1, &band.ev));
				const double wallMs = Timer::SysTime2TimeMs(Timer::GetSysTime() - tLaunch);
				VERBOSE("OpenCL kernel %s: first band %.0f ms until done, %.1f ms of it on the GPU", name, wallMs, EventMs(band.ev));
				firstLaunch = false;
			}
			inFlight.push_back(band);
			if (inFlight.size() >= 2)
				Finish();
		}
		while (!inFlight.empty())
			Finish();
		return totalMs;
	}

	// whether the planes of a level of the given size can stay on the device for the next one: the costs
	// buffer holds them meanwhile (InitializeScore overwrites every cost of the next level)
	bool CanUpscalePlanes(const cv::Size& size) const {
		return sizeof(cl_float4) * (size_t)size.area() <= costsBytes;
	}
	// the planes of the previous level (prevSize, in the planes buffer) scaled to the next level (size) on
	// the device as cv::resize INTER_NEAREST does on the host, their depths as the prior (lowDepths); the
	// index tables come from cv::resize itself (applied to the indices), so that the planes are the same
	void UpscalePlanes(Program& prog, const cv::Size& prevSize, const cv::Size& size) {
		ASSERT(CanUpscalePlanes(prevSize) && (size_t)size.area() <= area);
		cv::Mat1i cols(1, prevSize.width), rows(prevSize.height, 1), xmap, ymap;
		for (int i = 0; i < prevSize.width; ++i)
			cols(0, i) = i;
		for (int i = 0; i < prevSize.height; ++i)
			rows(i, 0) = i;
		cv::resize(cols, xmap, cv::Size(size.width, 1), 0, 0, cv::INTER_NEAREST);
		cv::resize(rows, ymap, cv::Size(1, size.height), 0, 0, cv::INTER_NEAREST);
		std::vector<cl_int> maps(xmap.begin(), xmap.end());
		maps.insert(maps.end(), ymap.begin(), ymap.end());
		if (maps.size() > indexMapsSize) {
			if (indexMaps)
				clReleaseMemObject(indexMaps);
			indexMapsSize = maps.size();
			indexMaps = CreateBuffer(CL_MEM_READ_ONLY, sizeof(cl_int) * indexMapsSize);
		}
		CL_CHECK(clEnqueueWriteBuffer(queue, indexMaps, CL_TRUE, 0, sizeof(cl_int) * maps.size(), maps.data(), 0, NULL, NULL));
		CL_CHECK(clEnqueueCopyBuffer(queue, planes, costs, 0, 0, sizeof(cl_float4) * (size_t)prevSize.area(), 0, NULL, NULL));
		const cl_int srcWidth = prevSize.width, width = size.width, height = size.height;
		CL_CHECK(clSetKernelArg(prog.upscalePlanes, 0, sizeof(cl_mem), &costs));
		CL_CHECK(clSetKernelArg(prog.upscalePlanes, 1, sizeof(cl_int), &srcWidth));
		CL_CHECK(clSetKernelArg(prog.upscalePlanes, 2, sizeof(cl_mem), &indexMaps));
		CL_CHECK(clSetKernelArg(prog.upscalePlanes, 3, sizeof(cl_int), &width));
		CL_CHECK(clSetKernelArg(prog.upscalePlanes, 4, sizeof(cl_int), &height));
		CL_CHECK(clSetKernelArg(prog.upscalePlanes, 5, sizeof(cl_mem), &planes));
		CL_CHECK(clSetKernelArg(prog.upscalePlanes, 6, sizeof(cl_mem), &lowDepths));
		const size_t local[2] = {PATCHMATCHCL_GROUP_X, PATCHMATCHCL_GROUP_Y};
		const size_t global[2] = {(size_t)(width + PATCHMATCHCL_GROUP_X - 1) / PATCHMATCHCL_GROUP_X * PATCHMATCHCL_GROUP_X,
			(size_t)(height + PATCHMATCHCL_GROUP_Y - 1) / PATCHMATCHCL_GROUP_Y * PATCHMATCHCL_GROUP_Y};
		CL_CHECK(clEnqueueNDRangeKernel(queue, prog.upscalePlanes, 2, NULL, global, local, 0, NULL, NULL));
	}

	// one pyramid level on the device: InitializeScore, the red-black iterations, FilterPlanes
	void Run(Program& prog, const PatchMatch::Params& params, int width, int height) {
		double& bandPixels = prog.BandPixels(width);
		cl_mem buffers[] = {views, kernelParams, images, depths, planes, lowDepths, costs, randStates, selectedViews};
		for (cl_uint a = 0; a < 9; ++a)
			CL_CHECK(clSetKernelArg(prog.initializeScore, a, sizeof(cl_mem), &buffers[a]));
		const double initMs = RunBands(prog.initializeScore, 9, (size_t)width, width, height, bandPixels, prog.firstLaunch[0], "InitializeScore");
		// the first bands of ProcessPixel from the time of InitializeScore on this image
		if (initMs > 0) {
			const SharedDevice::Lock lock(shared->mutex);
			const auto ratio = shared->firstPerInit.find(width);
			if (ratio != shared->firstPerInit.end())
				bandPixels = PATCHMATCHCL_BAND_TARGET_MS * width * height / (ratio->second * initMs);
		}
		for (cl_uint a = 0; a < 9; ++a)
			CL_CHECK(clSetKernelArg(prog.processPixel, a, sizeof(cl_mem), &buffers[a]));
		std::vector<float> rowCost; // of the last half-iteration of this level
		for (cl_int iter = 0; iter < params.nEstimationIters; ++iter) {
			CL_CHECK(clSetKernelArg(prog.processPixel, 9, sizeof(cl_int), &iter));
			for (cl_int parity = 0; parity < 2; ++parity) { // black, then red
				CL_CHECK(clSetKernelArg(prog.processPixel, 10, sizeof(cl_int), &parity));
				const double ms = RunBands(prog.processPixel, 11, (size_t)(width + 1) / 2, width, height, bandPixels, prog.firstLaunch[1], "ProcessPixel", &rowCost);
				if (iter == 0 && parity == 0 && initMs > 0) {
					const SharedDevice::Lock lock(shared->mutex);
					double& r = shared->firstPerInit[width];
					r = MAXF(r, ms / initMs);
				}
			}
		}
		if (params.fThresholdKeepCost > 0) {
			cl_mem filterBuffers[] = {views, kernelParams, planes, costs, selectedViews};
			for (cl_uint a = 0; a < 5; ++a)
				CL_CHECK(clSetKernelArg(prog.filterPlanes, a, sizeof(cl_mem), &filterBuffers[a]));
			RunBands(prog.filterPlanes, 5, (size_t)width, width, height, bandPixels, prog.firstLaunch[2], "FilterPlanes");
		}
	}

	// the confidence kernels of this worker, created at the first use; false if their program does not build
	bool GetConfidenceKernels() {
		if (confPrior)
			return true;
		if (confProgramFailed)
			return false;
		confProgram = shared->BuildConfidenceProgram();
		if (confProgram == NULL) {
			confProgramFailed = true;
			return false;
		}
		const cl_program program = confProgram;
		cl_int err;
		confPrior = clCreateKernel(program, "ConfidencePrior", &err); CL_CHECK(err);
		confSweep = clCreateKernel(program, "ConfidenceSweep", &err); CL_CHECK(err);
		confPosterior = clCreateKernel(program, "ConfidencePosterior", &err); CL_CHECK(err);
		return true;
	}

	// whether the reserved buffers hold the confidence recalibration of a reference of the given size and
	// the neighbors of the request, all of them pinhole cameras
	bool FitsConfidence(const cv::Size& size, const ConfAdjustRequest& request) const {
		if (request.spherical || confState == NULL || (size_t)size.area() > MINF(area, confArea))
			return false;
		for (const ConfNeighborHost& nb: request.neighbors)
			if (nb.spherical || (size_t)nb.width * (size_t)nb.height > confArea)
				return false;
		return true;
	}

	// the confidence recalibration (ConfidenceCL.cl) of a reference of the given size whose planes (normal,
	// depth) are in planes and whose confidence (the ZNCC cost if confFromCost) is in costs: the prior, a sweep
	// per neighbor in the order of the request, the posterior over costs, read back into confOut; the pixels
	// the ignore mask keep (if any) discards count as without depth. Nothing here blocks: the commands follow
	// those already in the queue, and FinishConfidence() waits for them; until then the mask, the maps of the
	// request and confOut must stay
	void EnqueueConfidence(int width, int height, bool hasNormal, bool confFromCost, const BitMatrix* keep,
		const ConfAdjustRequest& request, float* confOut) {
		ASSERT(confPrior && FitsConfidence(cv::Size(width, height), request) && confRead == NULL && confEvents.empty());
		const ConfRefine::Params& rp = request.params;
		ClConfParams p;
		p.fx = request.fx; p.fy = request.fy; p.cx = request.cx; p.cy = request.cy;
		p.invFx = 1.f/request.fx; p.invFy = 1.f/request.fy; // as the CPU sweep rounds them
		p.width = width; p.height = height;
		p.hasNormal = hasNormal ? 1 : 0;
		p.confFromCost = confFromCost ? 1 : 0;
		p.hasKeep = keep != NULL ? 1 : 0;
		p.s = rp.s; p.tau = rp.tau; p.kPrior = rp.kPrior; p.w0 = rp.w0; p.confFloor = rp.confFloor;
		p.minConfidence = rp.minConfidence; p.thDepth = rp.thDepth;
		p.lambdaViol = rp.lambdaViol; p.violMargin = rp.violMargin;
		p.epsConf = rp.epsConf;
		const size_t local[2] = {PATCHMATCHCL_GROUP_X, PATCHMATCHCL_GROUP_Y};
		const size_t global[2] = {(size_t)(width + PATCHMATCHCL_GROUP_X - 1) / PATCHMATCHCL_GROUP_X * PATCHMATCHCL_GROUP_X,
			(size_t)(height + PATCHMATCHCL_GROUP_Y - 1) / PATCHMATCHCL_GROUP_Y * PATCHMATCHCL_GROUP_Y};
		confEvents.reserve(request.neighbors.size() + 2);
		const auto Launch = [&](cl_kernel kernel) {
			cl_event ev;
			CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 2, NULL, global, local, 0, NULL, &ev));
			CL_CHECK(clFlush(queue));
			confEvents.push_back(ev);
		};
		// the writes do not block: the in-order queue runs each after the commands before it (the sweep of
		// the previous neighbor reads the same buffers), and their sources outlive FinishConfidence()
		if (keep) {
			// the bits of the mask, row-major from bit 0 of its first cell: its cells of 64 bits read as
			// pairs of 32 bits on a little-endian host
			static_assert(sizeof(BitMatrix::Type) % sizeof(uint32_t) == 0, "cells of the ignore mask");
			ASSERT(keep->size() == cv::Size(width, height));
			CL_CHECK(clEnqueueWriteBuffer(queue, confKeep, CL_FALSE, 0, sizeof(uint32_t) * (((size_t)width * (size_t)height + 31) / 32), keep->data, 0, NULL, NULL));
		}
		CL_CHECK(clSetKernelArg(confPrior, 0, sizeof(cl_mem), &planes));
		CL_CHECK(clSetKernelArg(confPrior, 1, sizeof(cl_mem), &confKeep));
		CL_CHECK(clSetKernelArg(confPrior, 2, sizeof(ClConfParams), &p));
		CL_CHECK(clSetKernelArg(confPrior, 3, sizeof(cl_mem), &confState));
		Launch(confPrior);
		CL_CHECK(clSetKernelArg(confSweep, 0, sizeof(cl_mem), &planes));
		CL_CHECK(clSetKernelArg(confSweep, 1, sizeof(cl_mem), &confKeep));
		CL_CHECK(clSetKernelArg(confSweep, 2, sizeof(ClConfParams), &p));
		CL_CHECK(clSetKernelArg(confSweep, 4, sizeof(cl_mem), &confNbDepths));
		CL_CHECK(clSetKernelArg(confSweep, 5, sizeof(cl_mem), &confNbNormalsConfs));
		CL_CHECK(clSetKernelArg(confSweep, 6, sizeof(cl_mem), &confState));
		for (const ConfNeighborHost& nb: request.neighbors) {
			ClConfNeighbor n;
			for (int i = 0; i < 9; ++i) { n.A[i] = nb.A[i]; n.Rrel[i] = nb.Rrel[i]; }
			for (int i = 0; i < 3; ++i) { n.b[i] = nb.b[i]; n.cn[i] = nb.cn[i]; }
			n.width = nb.width; n.height = nb.height;
			n.hasConf = nb.conf != NULL ? 1 : 0;
			n.hasNormal = nb.normal != NULL ? 1 : 0;
			// straight from the maps of the neighbor: its depths, then its normals followed by its confidences
			const size_t nbArea = (size_t)nb.width * (size_t)nb.height;
			CL_CHECK(clEnqueueWriteBuffer(queue, confNbDepths, CL_FALSE, 0, sizeof(float) * nbArea, nb.depth, 0, NULL, NULL));
			if (n.hasNormal)
				CL_CHECK(clEnqueueWriteBuffer(queue, confNbNormalsConfs, CL_FALSE, 0, 3 * sizeof(float) * nbArea, nb.normal, 0, NULL, NULL));
			if (n.hasConf)
				CL_CHECK(clEnqueueWriteBuffer(queue, confNbNormalsConfs, CL_FALSE, 3 * sizeof(float) * nbArea, sizeof(float) * nbArea, nb.conf, 0, NULL, NULL));
			CL_CHECK(clSetKernelArg(confSweep, 3, sizeof(ClConfNeighbor), &n));
			Launch(confSweep);
		}
		CL_CHECK(clSetKernelArg(confPosterior, 0, sizeof(cl_mem), &planes));
		CL_CHECK(clSetKernelArg(confPosterior, 1, sizeof(cl_mem), &confKeep));
		CL_CHECK(clSetKernelArg(confPosterior, 2, sizeof(ClConfParams), &p));
		CL_CHECK(clSetKernelArg(confPosterior, 3, sizeof(cl_mem), &confState));
		CL_CHECK(clSetKernelArg(confPosterior, 4, sizeof(cl_mem), &costs));
		Launch(confPosterior);
		CL_CHECK(clEnqueueReadBuffer(queue, costs, CL_FALSE, 0, sizeof(float) * (size_t)width * (size_t)height, confOut, 0, NULL, &confRead));
		CL_CHECK(clFlush(queue));
	}

	// waits for the recalibration of EnqueueConfidence(); returns the time of its kernels and of the longest
	// one in ms
	std::pair<double,double> FinishConfidence() {
		ASSERT(confRead != NULL);
		CL_CHECK(clWaitForEvents(1, &confRead));
		CL_CHECK(clReleaseEvent(confRead));
		confRead = NULL;
		double totalMs = 0, longestMs = 0;
		for (cl_event ev: confEvents) {
			const double ms = EventMs(ev);
			totalMs += ms;
			longestMs = MAXF(longestMs, ms);
			CL_CHECK(clReleaseEvent(ev));
		}
		confEvents.clear();
		longestConfKernelMs = MAXF(longestConfKernelMs, longestMs);
		return std::make_pair(totalMs, longestMs);
	}

	std::pair<double,double> RunConfidence(int width, int height, bool hasNormal, bool confFromCost, const BitMatrix* keep,
		const ConfAdjustRequest& request, float* confOut) {
		EnqueueConfidence(width, height, hasNormal, confFromCost, keep, request, confOut);
		return FinishConfidence();
	}
};


bool CL::IsDeviceAvailable()
{
	return SelectDevice() != NULL;
}

bool CL::DeviceMemory(size_t& freeMemory, size_t& totalMemory)
{
	const cl_device_id device = SelectDevice();
	if (device == NULL)
		return false;
	totalMemory = (size_t)DeviceInfo<cl_ulong>(device, CL_DEVICE_GLOBAL_MEM_SIZE);
	freeMemory = totalMemory;
	// for tests only: pretend this much device memory is free (also more than there is, to force a worker count)
	if (const char* const testFree = getenv("OPENMVS_OPENCL_TEST_FREE_MB")) {
		freeMemory = (size_t)std::strtoull(testFree, NULL, 10) << 20;
		VERBOSE("OpenCL: free device memory set to %u MiB by OPENMVS_OPENCL_TEST_FREE_MB", (unsigned)(freeMemory >> 20));
		return true;
	}
	// the memory counters of the amdgpu kernel driver (what other processes hold is not free); OpenCL itself
	// only reports the size
	if (DeviceInfoString(device, CL_DEVICE_EXTENSIONS).find("cl_khr_pci_bus_info") == String::npos)
		return true;
	cl_device_pci_bus_info_khr bus;
	if (clGetDeviceInfo(device, CL_DEVICE_PCI_BUS_INFO_KHR, sizeof(bus), &bus, NULL) != CL_SUCCESS)
		return true;
	const String dir(String::FormatString("/sys/bus/pci/devices/%04x:%02x:%02x.%x/", bus.pci_domain, bus.pci_bus, bus.pci_device, bus.pci_function));
	unsigned long long total = 0, used = 0;
	std::ifstream fTotal(dir + "mem_info_vram_total"), fUsed(dir + "mem_info_vram_used");
	if (!(fTotal >> total) || !(fUsed >> used) || total == 0 || used > total)
		return true;
	totalMemory = (size_t)total;
	freeMemory = (size_t)(total - used);
	return true;
}

size_t CL::WorkerDeviceMemory(const cv::Size& layerSize, int numImages, const cv::Size& refSize, bool bGeomConsistency, bool bConfidence)
{
	ASSERT(layerSize.area() > 0 && refSize.area() > 0 && numImages > 1);
	// the image arrays occupy ~6% more than their texels on radeonsi/Polaris (tiling; measured 1.06 at 2560x1704
	// and 3000x2000): an eighth is reserved; per pixel of the reference the planes (float4), costs, RNG states,
	// selected views and the low-resolution depths
	const size_t layers = (size_t)numImages + (bGeomConsistency ? (size_t)numImages - 1 : 0);
	// the confidence recalibration adds the state (float4) and a neighbor's depth and normal+confidence (float,
	// float4) per pixel of the reference, and a bit of the ignore mask
	return (size_t)layerSize.area() * layers * sizeof(float) * 9 / 8 +
		(size_t)refSize.area() * (sizeof(cl_float4) + 4 * sizeof(float)) +
		(bConfidence ? (size_t)refSize.area() * (2 * sizeof(cl_float4) + sizeof(float)) + (size_t)refSize.area() / 8 : 0);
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

void CL::PatchMatch::Reserve(const cv::Size& layerSize, int numImages, const cv::Size& refSize, bool bGeomConsistency, bool bConfidence)
{
	ASSERT(impl->valid && layerSize.area() > 0 && refSize.area() > 0 && numImages > 1);
	if (!impl->FitsImageArray(layerSize.width, layerSize.height, numImages) || !impl->FitsReference(refSize))
		return; // such depth-maps go to the CPU (EstimateDepthMap)
	impl->Reserve(layerSize.width, layerSize.height, numImages, bGeomConsistency, refSize, bConfidence);
	impl->reserved = true;
}

void CL::PatchMatch::Release()
{
	if (impl->numDepthMaps)
		VERBOSE("OpenCL PatchMatch: %u depth-maps%s, longest band %.0f ms (target %.0f ms)", impl->numDepthMaps,
			params.bGeomConsistency ? " with geometric consistency" : "", impl->longestBandMs, PATCHMATCHCL_BAND_TARGET_MS);
	if (impl->numConfMaps)
		VERBOSE("OpenCL PatchMatch: %u confidence-maps recalibrated, longest kernel %.1f ms", impl->numConfMaps, impl->longestConfKernelMs);
	impl->numDepthMaps = 0;
	impl->longestBandMs = 0;
	impl->numConfMaps = 0;
	impl->longestConfKernelMs = 0;
}

// the flow of MVS::CUDA::PatchMatch::EstimateDepthMap (PatchMatchCUDA.cpp) for pinhole views
bool CL::PatchMatch::EstimateDepthMap(const PlatformArr& platforms, DepthData& depthData, ConfAdjustRequest* pConfRequest)
{
	TD_TIMER_STARTD();
	ASSERT(impl->valid);
	ASSERT(depthData.images.size() > 1);
	const IIndex numImages = depthData.images.size();
	ASSERT(numImages - 1 <= OPTDENSE::MAX_ESTIMATION_NEIGHBORS);

	// what this backend cannot estimate goes to the CPU, decided before anything is changed: spherical
	// views, and images whose arrays or per-pixel buffers exceed the device limits at full resolution (the
	// largest level)
	int layerW = 0, layerH = 0;
	for (const DepthData::ViewData& view: depthData.images) {
		if (view.IsSpherical())
			return false;
		layerW = MAXF(layerW, view.image.cols);
		layerH = MAXF(layerH, view.image.rows);
	}
	if (!impl->FitsImageArray(layerW, layerH, (int)numImages) || !impl->FitsReference(depthData.images.front().image.size()) ||
		(params.bGeomConsistency && !impl->FitsImageArray(layerW, layerH, (int)numImages - 1))) {
		VERBOSE("OpenCL: the %u images of %dx%d exceed the device limits; depth-map %u estimated on the CPU",
			numImages, layerW, layerH, depthData.GetView().GetID());
		return false;
	}
	// the confidence recalibration (AdjustConfidence) does not run on this instance meanwhile
	const std::lock_guard<std::mutex> busy(impl->busy);
	impl->longestBandMsDepthMap = 0;

	// multi-resolution
	DepthData& fullResDepthData(depthData);
	const unsigned totalScaleNumber(params.bGeomConsistency ? 0u : OPTDENSE::nSubResolutionLevels);
	DepthMap lowResDepthMap;
	NormalMap lowResNormalMap;
	ViewsMap lowResViewsMap;
	params.nNumViews = (int)numImages-1;
	params.nInitTopK = MINF(Params().nInitTopK, params.nNumViews); // from the default each time: the object is reused
	params.fDepthMin = depthData.dMin;
	params.fDepthMax = depthData.dMax;
	Impl::Program& prog = impl->GetProgram(params.nNumViews, params.bGeomConsistency);
	const int maxPixelViews(MINF(params.nNumViews, 4));
	// the ignore mask of the reference, at the resolution of the estimate, applied at the end
	BitMatrix mask;
	const bool bMasked(DepthEstimator::ImportIgnoreMask(*depthData.GetView().pImageData, platforms, depthData.images.front().image.size(), OPTDENSE::nIgnoreMaskLabel, mask));
	// the confidence recalibration fused into this estimation (see below), and when it was enqueued
	bool bFusedConf = false;
	SEACAVE::Timer::SysType confStart = 0;
	std::vector<ClView> clViews(numImages);
	size_t numNonFinite = 0;
	// the device buffers for the full resolution, so that no level grows them: the planes of a level can
	// then stay on the device for the next one (UpscalePlanes); only the full resolution is read back
	impl->Reserve(layerW, layerH, (int)numImages, params.bGeomConsistency, depthData.images.front().image.size());
	cv::Size prevSize; // the size of the previous level, if its planes stayed on the device
	for (unsigned scaleNumber = totalScaleNumber+1; scaleNumber-- > 0; ) {
		// initialize
		const float scale = 1.f / POWI(2, scaleNumber);
		DepthData currentDepthData(DepthMapsData::ScaleDepthData(fullResDepthData, scale));
		DepthData& depthData(scaleNumber==0 ? fullResDepthData : currentDepthData);
		const Image8U::Size size(depthData.images.front().image.size());
		params.bLowResProcessed = false;
		if (scaleNumber != totalScaleNumber) {
			// all resolutions, but the smallest one, if multi-resolution is enabled
			params.bLowResProcessed = true;
			if (prevSize.area() > 0) {
				// the planes are scaled on the device; the maps receive the read-back of the full resolution
				if (scaleNumber == 0) {
					depthData.depthMap.create(size);
					depthData.normalMap.create(size);
					depthData.viewsMap.create(size);
				}
			} else {
				// INTER_NEAREST preserves [dMin, dMax] / normalized-normals / correct-view-IDs
				cv::resize(lowResDepthMap, depthData.depthMap, size, 0, 0, cv::INTER_NEAREST);
				cv::resize(lowResNormalMap, depthData.normalMap, size, 0, 0, cv::INTER_NEAREST);
				cv::resize(lowResViewsMap, depthData.viewsMap, size, 0, 0, cv::INTER_NEAREST);
			}
		} else {
			if (totalScaleNumber > 0) {
				// smallest resolution, when multi-resolution is enabled
				fullResDepthData.depthMap.release();
				fullResDepthData.normalMap.release();
				fullResDepthData.confMap.release();
				fullResDepthData.viewsMap.release();
			}
			// smallest resolution if multi-resolution is enabled; highest otherwise
			if (depthData.viewsMap.empty())
				depthData.viewsMap.create(size);
		}
		if (scaleNumber == 0) {
			// highest resolution
			if (depthData.confMap.empty())
				depthData.confMap.create(size);
		}

		// set keep threshold to:
		params.fThresholdKeepCost = OPTDENSE::fNCCThresholdKeep;
		if (totalScaleNumber) {
			// multi-resolution enabled
			if (scaleNumber > 0 && scaleNumber != totalScaleNumber) {
				// all sub-resolutions, but the smallest and highest
				params.fThresholdKeepCost = 0.f; // disable filtering
			} else if (scaleNumber == totalScaleNumber || (!params.bGeomConsistency && OPTDENSE::nEstimationGeometricIters)) {
				// smallest sub-resolution OR highest resolution and geometric consistency is not running but enabled
				params.fThresholdKeepCost = OPTDENSE::fNCCThresholdKeep*1.2f;
			}
		} else {
			// multi-resolution disabled
			if (!params.bGeomConsistency && OPTDENSE::nEstimationGeometricIters) {
				// geometric consistency is not running but enabled
				params.fThresholdKeepCost = OPTDENSE::fNCCThresholdKeep*1.2f;
			}
		}

		// the device buffers, then the views: cameras relative to the reference (the centers taken from
		// the reference center in double before the conversion to float, as the CUDA backend does), the
		// images and, with the geometric consistency, the depth-maps of the neighbors on the image grid
		int levelW = 0, levelH = 0;
		for (const DepthData::ViewData& view: depthData.images) {
			levelW = MAXF(levelW, view.image.cols);
			levelH = MAXF(levelH, view.image.rows);
		}
		impl->Reserve(levelW, levelH, (int)numImages, params.bGeomConsistency, size);
		const SEACAVE::Point3& centerRef = depthData.images[0].camera.C;
		const SEACAVE::Matrix3x3f Rref(depthData.images[0].camera.R);
		uint32_t numDepthLayers = 0;
		for (IIndex i = 0; i < numImages; ++i) {
			const DepthData::ViewData& view = depthData.images[i];
			const Image32F& image = view.image;
			const SEACAVE::Matrix3x3f K(view.camera.K), R(view.camera.R);
			const SEACAVE::Point3f C(view.camera.C - centerRef); // the reference center is (0,0,0)
			ClView& v = clViews[i];
			v.fx = K(0,0); v.fy = K(1,1); v.cx = K(0,2); v.cy = K(1,2);
			// UploadCameras (PatchMatchCUDA.cu): R*Rref^T, t = R*(Cref - C), in float
			for (int r = 0; r < 3; ++r) {
				for (int k = 0; k < 3; ++k)
					v.R[r*3+k] = R(r,0)*Rref(k,0) + R(r,1)*Rref(k,1) + R(r,2)*Rref(k,2);
				v.t[r] = R(r,0)*(-C.x) + R(r,1)*(-C.y) + R(r,2)*(-C.z);
			}
			// the view center -R^T*t in double (the geometric consistency of the kernels relies on it)
			for (int k = 0; k < 3; ++k)
				v.C[k] = (float)-((double)v.R[0*3+k]*v.t[0] + (double)v.R[1*3+k]*v.t[1] + (double)v.R[2*3+k]*v.t[2]);
			v.width = image.cols;
			v.height = image.rows;
			v.imageLayer = (uint32_t)i;
			v.depthLayer = NO_LAYER;
			impl->WriteLayer(impl->images, (int)i, image);
			if (params.bGeomConsistency && i > 0 && !view.depthMap.empty()) {
				// set previously computed depth-map
				DepthMap depthMap(view.depthMap);
				if (depthMap.size() != image.size()) // a neighbor image scaled onto its uniform grid
					MVS::Image::ResizeUniform(depthMap, depthMap, image.size(), cv::INTER_LINEAR);
				v.depthLayer = numDepthLayers;
				impl->WriteLayer(impl->depths, (int)numDepthLayers++, depthMap);
			}
		}
		CL_CHECK(clEnqueueWriteBuffer(impl->queue, impl->views, CL_TRUE, 0, sizeof(ClView) * numImages, clViews.data(), 0, NULL, NULL));
		const ClParams clParams = {params.fDepthMin, params.fDepthMax, params.nInitTopK, params.bLowResProcessed ? 1 : 0, params.fThresholdKeepCost};
		CL_CHECK(clEnqueueWriteBuffer(impl->queue, impl->kernelParams, CL_TRUE, 0, sizeof(ClParams), &clParams, 0, NULL, NULL));

		// load depth-map and normal-map into device memory, or scale the planes of the previous level there
		const size_t area = (size_t)size.area();
		cl_float4* const estimates = impl->hostPlanes.data();
		if (prevSize.area() > 0) {
			ASSERT(params.bLowResProcessed);
			impl->UpscalePlanes(prog, prevSize, size);
		} else {
			ASSERT(depthData.depthMap.size() == size && depthData.normalMap.size() == size);
			for (int r = 0; r < depthData.depthMap.rows; ++r) {
				const int baseIndex = r * depthData.depthMap.cols;
				for (int c = 0; c < depthData.depthMap.cols; ++c) {
					const Normal& n = depthData.normalMap(r, c);
					cl_float4& depthNormal = estimates[baseIndex + c];
					depthNormal.s[0] = n.x; depthNormal.s[1] = n.y; depthNormal.s[2] = n.z;
					depthNormal.s[3] = depthData.depthMap(r, c);
				}
			}
			CL_CHECK(clEnqueueWriteBuffer(impl->queue, impl->planes, CL_TRUE, 0, sizeof(cl_float4) * area, estimates, 0, NULL, NULL));
			// load low resolution depth-map into device memory
			if (params.bLowResProcessed) {
				ASSERT(depthData.depthMap.isContinuous());
				CL_CHECK(clEnqueueWriteBuffer(impl->queue, impl->lowDepths, CL_TRUE, 0, sizeof(float) * area, depthData.depthMap.ptr<float>(), 0, NULL, NULL));
			}
		}

		// run the kernels; the planes of a sub-resolution stay on the device for the next level, if they fit
		// the buffer that holds them meanwhile; else read back the planes, the costs (into the confidence-map,
		// if any, unless the fused confidence recalibration below replaces it) and the selected views (bit-mask,
		// into the views-map)
		impl->Run(prog, params, size.width, size.height);
		// (so the check for non-finite values covers only the full resolution)
		if (scaleNumber > 0 && impl->CanUpscalePlanes(size)) {
			prevSize = size;
			continue;
		}
		// the maps of a level after one whose planes stayed on the device are not allocated yet
		prevSize = cv::Size();
		depthData.depthMap.create(size);
		depthData.normalMap.create(size);
		depthData.viewsMap.create(size);
		ASSERT(depthData.viewsMap.isContinuous());
		if (scaleNumber == 0 && pConfRequest && params.bGeomConsistency) {
			const ConfidenceMap& confMap = depthData.confMap;
			ASSERT(!pConfRequest->spherical);
			bFusedConf = !confMap.empty() && confMap.isContinuous() && confMap.size() == size &&
				impl->FitsConfidence(size, *pConfRequest) && impl->GetConfidenceKernels();
		}
		CL_CHECK(clEnqueueReadBuffer(impl->queue, impl->planes, CL_FALSE, 0, sizeof(cl_float4) * area, estimates, 0, NULL, NULL));
		if (!depthData.confMap.empty() && !bFusedConf) {
			ASSERT(depthData.confMap.isContinuous() && depthData.confMap.size() == size);
			CL_CHECK(clEnqueueReadBuffer(impl->queue, impl->costs, CL_FALSE, 0, sizeof(float) * area, depthData.confMap.ptr<float>(), 0, NULL, NULL));
		}
		if (bFusedConf) {
			// the recalibration runs on the device while the host unpacks the maps read before it
			cl_event viewsRead;
			CL_CHECK(clEnqueueReadBuffer(impl->queue, impl->selectedViews, CL_FALSE, 0, sizeof(uint32_t) * area, depthData.viewsMap.getData(), 0, NULL, &viewsRead));
			confStart = SEACAVE::Timer::GetSysTime();
			impl->EnqueueConfidence(size.width, size.height, true, true, bMasked ? &mask : NULL, *pConfRequest, depthData.confMap.ptr<float>());
			CL_CHECK(clWaitForEvents(1, &viewsRead));
			CL_CHECK(clReleaseEvent(viewsRead));
		} else
			CL_CHECK(clEnqueueReadBuffer(impl->queue, impl->selectedViews, CL_TRUE, 0, sizeof(uint32_t) * area, depthData.viewsMap.getData(), 0, NULL, NULL));

		// load depth-map, normal-map and confidence-map from device memory
		for (int r = 0; r < depthData.depthMap.rows; ++r) {
			for (int c = 0; c < depthData.depthMap.cols; ++c) {
				const int index = r * depthData.depthMap.cols + c;
				const cl_float4& depthNormal = estimates[index];
				const Depth depth = depthNormal.s[3];
				if (!ISFINITE(depth) || !ISFINITE(depthNormal.s[0]) || !ISFINITE(depthNormal.s[1]) || !ISFINITE(depthNormal.s[2]))
					++numNonFinite;
				ASSERT(ISFINITE(depth));
				depthData.depthMap(r, c) = depth;
				depthData.normalMap(r, c) = Normal(depthNormal.s[0], depthNormal.s[1], depthNormal.s[2]);
				if (scaleNumber == 0) {
					// converted ZNCC [0-2] score, where 0 is best, to [0-1] confidence, where 1 is best (unless the
					// fused recalibration writes the confidence-map)
					ASSERT(!depthData.confMap.empty());
					if (!bFusedConf) {
						float& conf = depthData.confMap(r, c);
						if (!ISFINITE(conf))
							++numNonFinite;
						conf = conf >= 1.f ? 0.f : 1.f - conf;
					}
					// map pixel views from bit-mask to index
					ViewsID& views = depthData.viewsMap(r, c);
					if (depth > 0) {
						const uint32_t bitviews(*reinterpret_cast<const uint32_t*>(views.val));
						int j = 0;
						for (int i = 0; i < 32; ++i) {
							if (bitviews & (1u << i)) {
								views[j] = i;
								if (++j == maxPixelViews)
									break;
							}
						}
						while (j < 4)
							views[j++] = 255;
					} else
						views = ViewsID(255, 255, 255, 255);
				}
			}
		}

		// remember sub-resolution estimates for next iteration
		if (scaleNumber > 0) {
			lowResDepthMap = depthData.depthMap;
			lowResNormalMap = depthData.normalMap;
			lowResViewsMap = depthData.viewsMap;
		}
	}
	if (numNonFinite)
		VERBOSE("error: OpenCL PatchMatch: %u non-finite values in depth-map %u", (unsigned)numNonFinite, depthData.GetView().GetID());

	// the confidence recalibration fused into the last geometric-consistency iteration (as the CUDA backend),
	// enqueued after the read-back of the full resolution (bFusedConf): from the planes and the raw costs still
	// on the device (the pixels the ignore mask discards count as without depth), with the neighbor maps of the
	// request, into the confidence-map. Where this instance cannot (a spherical neighbor, too small buffers, the
	// kernels do not build), done stays false and the caller's epilogue recalibrates the confidence converted above
	if (bFusedConf) {
		ConfidenceMap& confMap = depthData.confMap;
		const std::pair<double,double> ms(impl->FinishConfidence());
		size_t numNonFiniteConf = 0;
		for (size_t i = 0, area = (size_t)confMap.area(); i < area; ++i)
			if (!ISFINITE(confMap.ptr<float>()[i]))
				++numNonFiniteConf;
		if (numNonFiniteConf)
			VERBOSE("error: OpenCL confidence: %u non-finite values in depth-map %u", (unsigned)numNonFiniteConf, depthData.GetView().GetID());
		pConfRequest->done = true;
		++impl->numConfMaps;
		DEBUG_EXTRA("Confidence-map %3u adjusted on the GPU using %u other images (fused): kernels %.1f ms, longest %.1f ms (%.1f ms)",
			depthData.GetView().GetID(), (unsigned)pConfRequest->neighbors.size(), ms.first, ms.second,
			SEACAVE::Timer::SysTime2TimeMs(SEACAVE::Timer::GetSysTime() - confStart));
	}

	// apply ignore mask
	if (bMasked)
		depthData.ApplyIgnoreMask(mask);

	++impl->numDepthMaps;
	impl->longestBandMs = MAXF(impl->longestBandMs, impl->longestBandMsDepthMap);
	DEBUG_EXTRA("Depth-map for image %3u %s: %dx%d, longest band %.0f ms (%s)", depthData.images.front().GetID(),
		depthData.images.GetSize() > 2 ?
		String::FormatString("estimated using %2u images", depthData.images.size()-1).c_str() :
		String::FormatString("with image %3u estimated", depthData.images[1].GetID()).c_str(),
		depthData.depthMap.cols, depthData.depthMap.rows, impl->longestBandMsDepthMap, TD_TIMER_GET_FMT().c_str());
	return true;
}
/*----------------------------------------------------------------*/

// the recalibration of METAL::PatchMatch::AdjustConfidence (the epilogue of SceneDensify) with the kernels of
// ConfidenceCL.cl: the reference maps are uploaded into the planes and costs buffers of this instance
bool CL::PatchMatch::AdjustConfidence(DepthData& depthData, const ConfAdjustRequest& request)
{
	TD_TIMER_STARTD();
	ASSERT(impl->valid);
	const DepthMap& depthMap = depthData.depthMap;
	const NormalMap& normalMap = depthData.normalMap;
	ConfidenceMap& confMap = depthData.confMap;
	ASSERT(request.spherical == depthData.GetView().IsSpherical());
	if (depthMap.empty() || confMap.size() != depthMap.size() || !confMap.isContinuous() ||
		(!normalMap.empty() && normalMap.size() != depthMap.size()) ||
		!impl->FitsConfidence(depthMap.size(), request))
		return false;
	// an instance busy with an estimation (more threads than instances) is not waited for
	const std::unique_lock<std::mutex> busy(impl->busy, std::try_to_lock);
	if (!busy.owns_lock() || !impl->GetConfidenceKernels())
		return false;
	const int width(depthMap.cols), height(depthMap.rows);
	const size_t area = (size_t)width * (size_t)height;
	cl_float4* const planes = impl->hostPlanes.data();
	for (int r = 0; r < height; ++r) {
		for (int c = 0; c < width; ++c) {
			const Normal n(normalMap.empty() ? Normal::ZERO : normalMap(r,c));
			cl_float4& v = planes[r*width + c];
			v.s[0] = n.x; v.s[1] = n.y; v.s[2] = n.z;
			v.s[3] = depthMap(r,c);
		}
	}
	CL_CHECK(clEnqueueWriteBuffer(impl->queue, impl->planes, CL_TRUE, 0, sizeof(cl_float4) * area, planes, 0, NULL, NULL));
	CL_CHECK(clEnqueueWriteBuffer(impl->queue, impl->costs, CL_TRUE, 0, sizeof(float) * area, confMap.ptr<float>(), 0, NULL, NULL));
	const std::pair<double,double> ms(impl->RunConfidence(width, height, !normalMap.empty(), false, NULL, request, confMap.ptr<float>()));
	size_t numNonFinite = 0;
	for (size_t i = 0; i < area; ++i)
		if (!ISFINITE(confMap.ptr<float>()[i]))
			++numNonFinite;
	if (numNonFinite)
		VERBOSE("error: OpenCL confidence: %u non-finite values in depth-map %u", (unsigned)numNonFinite, depthData.GetView().GetID());
	++impl->numConfMaps;
	DEBUG_EXTRA("Confidence-map %3u adjusted on the GPU using %u other images: kernels %.1f ms, longest %.1f ms (%s)",
		depthData.GetView().GetID(), (unsigned)request.neighbors.size(), ms.first, ms.second, TD_TIMER_GET_FMT().c_str());
	return true;
}
/*----------------------------------------------------------------*/

#pragma pop_macro("VERBOSE")

#endif // _USE_OPENCL
