/*
* SceneRefineCL.cpp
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
#include "Scene.h"
#include "SceneRefineCommon.h"

using namespace MVS;

#ifdef _USE_OPENCL

#include "CLDevice.h"

#include "SceneRefineCL_cl.h" // kSceneRefineCL: the embedded SceneRefineCL.cl

#include <memory>

// D E F I N E S ///////////////////////////////////////////////////

#ifdef _USE_OPENMP
#define MESHCLOPT_USE_OPENMP
#endif

#pragma push_macro("VERBOSE")
#undef VERBOSE
#define VERBOSE(...) LOG(lt, __VA_ARGS__)
DEFINE_LOG_NAME(lt, _T("RefineCL"));


// S T R U C T S ///////////////////////////////////////////////////

typedef Mesh::Vertex Vertex;
typedef Mesh::VIndex VIndex;
typedef Mesh::Face Face;
typedef Mesh::FIndex FIndex;

// the kernels' Camera (SceneRefineCL.cl), passed by value: a pinhole view at the current scale
struct ClCamera {
	float fx, fy, cx, cy;
	float R[9]; // world -> camera, row-major
	float C[3];
	int32_t width, height;
};
static_assert(sizeof(ClCamera) == 72, "layout of the Camera of SceneRefineCL.cl");

static ClCamera MakeCLCamera(const Camera& camera, const Image8U::Size& size)
{
	ASSERT(!camera.IsSpherical());
	ASSERT(camera.K(0,1) == 0 && camera.K(1,0) == 0 && camera.K(2,0) == 0 && camera.K(2,1) == 0 && camera.K(2,2) == 1);
	ASSERT(size.width > 0 && size.height > 0);
	ClCamera cam;
	cam.fx = (float)camera.K(0,0); cam.fy = (float)camera.K(1,1);
	cam.cx = (float)camera.K(0,2); cam.cy = (float)camera.K(1,2);
	const Matrix3x3f R(camera.R);
	for (int i=0; i<9; ++i)
		cam.R[i] = R.val[i];
	const Point3f C(camera.C);
	cam.C[0] = C.x; cam.C[1] = C.y; cam.C[2] = C.z;
	cam.width = size.width; cam.height = size.height;
	ASSERT(cam.fx > 0 && cam.fy > 0);
	return cam;
}

// the OpenCL port of MeshRefineCUDA (SceneRefineCUDA.cpp): the same members and order of the work, for
// pinhole cameras (docs/design/MeshRefinement.md). Unlike CUDA it checks its device memory: before the
// refinement against an estimate of what it will hold (DeviceMemoryEstimate), and at every allocation
// against the same budget; a refinement that does not fit fails (Failed()), and the caller falls back to
// the CPU. Every allocation stays counted against the budget when it is released, because rusticl/radeonsi
// return the memory of released objects only lazily (see PatchMatchCL.cpp).
class MeshRefineCL {
public:
	// a device buffer that only grows (see the class note)
	struct Buffer {
		cl_mem mem = NULL;
		size_t size = 0;
		void Release() { if (mem) clReleaseMemObject(mem); mem = NULL; size = 0; }
	};
	// store necessary data about a view
	struct View {
		Image8U::Size size;
		cl_mem image = NULL; // image2d_t CL_R/CL_FLOAT like the CPU's View::image, bilinearly filtered by the sampler of the kernels
		cl_mem imageGrad[2] = {NULL, NULL}; // x/y derivatives (ComputeRefineImageGradient), stencil modes 0 and 2 only
		Buffer faceMap; // the face covering each pixel (NO_ID none), sized for the finest scale
		Buffer keepMask; // one byte per pixel (non-zero = keep), only when the view has a mask (keepMaskValid)
		bool keepMaskValid = false;
		void ReleaseImages() {
			for (cl_mem* m: {&image, &imageGrad[0], &imageGrad[1]})
				if (*m) { clReleaseMemObject(*m); *m = NULL; }
		}
	};
	typedef CLISTDEF2(View) ViewsArr;
	// one view's images at a scale as the host prepares them (see MeshRefineCUDA::HostView)
	struct HostView {
		Image32F image;
		Image32F imageGrad[2];
		BitMatrix keepMask; // empty == no mask == keep everything
		uint32_t width = 0, height = 0;
		Camera camera;
	};
	typedef CLISTDEF2(HostView) HostViewsArr;

public:
	MeshRefineCL(Scene& _scene, unsigned _nAlternatePair=true, float _weightRegularity=1.5f, unsigned _nResolutionLevel=0, unsigned _nMinResolution=640, unsigned nMaxViews=8);
	~MeshRefineCL();

	bool IsValid() const { return valid && !pairs.IsEmpty(); }
	// an allocation exceeded the budget (reported): nothing is computed any more
	bool Failed() const { return bFailed; }

	bool InitKernels();
	// the device memory the refinement is estimated to need (images of every scale, the finest scale's face
	// maps and per-pixel scratch, the input mesh during the preparation of the first scale), and the budget
	// it may use (the free memory less a twentieth of the device and 64MB, as the depth-map workers)
	size_t DeviceMemoryEstimate(unsigned nScales, float fScaleStep) const;
	size_t DeviceMemoryBudget() const { return budget; }

	bool InitImages(float scale, float sigma=0);
	void PrefetchImages(float scale, float sigma);
	bool PrepareImages(float scale, float sigma);
	bool UploadImages();

	void ListVertexFacesPre();
	void ListVertexFacesPost();
	void ListCameraFaces(bool bOwnerBits=false);
	// rasterize the mesh into one view (the three passes of SceneRefineCL.cl), and its owner bits if wanted
	void ProjectMesh(const Camera& camera, const Image8U::Size& size, uint32_t idxImage, bool bOwnerBits);
	void ListFaceAreas(Mesh::AreaArr& maxAreas);
	void ComputeNormalFaces();
	bool ScoreMesh(MeshRefineStep::Terms& terms);
	void ComputeSmoothnessGradient(uint32_t numVertices);

	// float offsets of the fields of `terms`/`termsHost` for N vertices (MeshRefineCUDA::TermsLayout)
	struct TermsLayout {
		size_t photoGrad, lap, bilap, photoCount, footprint, sums, size;
		explicit TermsLayout(size_t N) : photoGrad(0), lap(3*N), bilap(6*N), photoCount(9*N), footprint(10*N), sums(11*N), size(11*N+2) {}
	};
	uint32_t NumDirections() const { return (uint32_t)pairs.GetSize() * (nAlternatePair == 0 ? 2u : 1u); }
	// the owner bits of one view: (numFaces+31)/32 words per view, in image order
	size_t OwnerWords() const { return ((size_t)scene.mesh.faces.GetSize() + 31) / 32; }
	static void* STCALL PrefetchWorker(void* pData);

protected:
	// a buffer of at least `size` bytes, counted against the budget; false (reported, Failed()) if it does not fit
	bool Ensure(Buffer& buffer, size_t size, const char* what);
	// a blocking upload into the buffer, grown if needed
	bool Upload(Buffer& buffer, const void* data, size_t size, const char* what);
	cl_mem CreateImage(const Image32F& image, const char* what);
	bool Account(size_t size, const char* what);
	template <typename... Args>
	void Launch(cl_kernel kernel, size_t numItems, const Args&... args);
	cl_kernel Kernel(const char* name);

public:
	const float weightRegularity; // a scalar regularity weight to balance between photo-consistency and regularization terms
	const unsigned nResolutionLevel; // how many times to scale down the images before mesh optimization
	const unsigned nMinResolution; // do not scale the images below this resolution (longest side, px)
	unsigned nAlternatePair; // using an image pair alternatively as reference image (0 - both, 1 - alternate, 2 - only left, 3 - only right)
	unsigned iteration; // current refinement iteration
	unsigned nScale; // current refinement scale (0-based, coarsest first), for the log

	float S; // reliability-weighted photo-consistency score (see MeshRefineCUDA::S)

	Scene& scene; // the mesh vertices and faces

	// constant the entire time
	ImageArr& images;
	ViewsArr views; // views' data
	PairIdxArr pairs; // image pairs used to refine the mesh

	// the device, its queue and the kernels
	std::shared_ptr<CL::Device> dev;
	cl_command_queue queue = NULL;
	cl_program program = NULL;
	cl_kernel kProjectMeshDepth = NULL, kProjectMeshFace = NULL, kProjectMeshOwners = NULL;
	cl_kernel kComputeFaceNormal = NULL, kComputeSmoothnessGradient = NULL, kFaceHistogram = NULL, kReduceFaceAreasPair = NULL;
	bool valid = false;
	// device memory: the budget, what was allocated so far (never decreased, see the class note), a failed allocation
	size_t budget = 0, allocated = 0;
	bool bFailed = false;

	Buffer vertices, faces, faceNormals;
	// the scratch of the largest view: the rasterizer's depth bits, the warp mask, the direction bits, the
	// warped image B in A, the photometric sums and the depth map of the reference view
	Buffer projDepth, mask, dirBits, imageAB, gradSum, depthA;
	Buffer statsBlockSums; // 2 floats per window-statistics block of every pair-direction of one evaluation
	Buffer terms; // the raw per-vertex terms of one evaluation (TermsLayout), downloaded at once into termsHost
	std::vector<float> termsHost;
	Buffer vertexVerticesCont, vertexVerticesSizes, vertexVerticesPointers, vertBoundary;
	Buffer vertexFacesCont, vertexFacesSizes, vertexFacesPointers;
	Buffer faceHist[2], faceAreas; // ListFaceAreas() scratch: two per-view face histograms and the reduced per-face areas
	Buffer ownerBits; // per view, one bit per face set iff the face won at least one pixel (OwnerWords() words per view)

	// the next scale's images, prepared by PrefetchImages()' thread while this scale runs
	HostViewsArr hostViews;
	SEACAVE::Thread prefetchThread;
	float prefetchScale = 0, prefetchSigma = 0;
	bool prefetchPending = false;
	bool prefetchResult = false;
};

MeshRefineCL::MeshRefineCL(Scene& _scene, unsigned _nAlternatePair, float _weightRegularity, unsigned _nResolutionLevel, unsigned _nMinResolution, unsigned nMaxViews)
	:
	weightRegularity(_weightRegularity),
	nResolutionLevel(_nResolutionLevel),
	nMinResolution(_nMinResolution),
	nAlternatePair(_nAlternatePair),
	iteration(0),
	nScale(0),
	S(0),
	scene(_scene),
	images(_scene.images)
{
	if (!InitKernels())
		return;
	// keep only best neighbor views for each image
	std::unordered_set<uint64_t> mapPairs;
	mapPairs.reserve(images.GetSize()*nMaxViews);
	FOREACH(idxImage, images) {
		ViewScoreArr neighbors;
		if (!SelectRefineNeighbors(scene, idxImage, nMaxViews, neighbors))
			continue;
		for (const ViewScore& neighbor: neighbors) {
			ASSERT(images[neighbor.ID].IsValid());
			mapPairs.insert(MakePairIdx((uint32_t)idxImage, neighbor.ID));
		}
	}
	pairs.Reserve(mapPairs.size());
	for (uint64_t pair: mapPairs)
		pairs.AddConstruct(pair);
}
MeshRefineCL::~MeshRefineCL()
{
	prefetchThread.join();
	if (queue)
		clFinish(queue);
	for (View& view: views) {
		view.ReleaseImages();
		view.faceMap.Release();
		view.keepMask.Release();
	}
	for (Buffer* b: {&vertices, &faces, &faceNormals, &projDepth, &mask, &dirBits, &imageAB, &gradSum, &depthA, &statsBlockSums, &terms,
			&vertexVerticesCont, &vertexVerticesSizes, &vertexVerticesPointers, &vertBoundary,
			&vertexFacesCont, &vertexFacesSizes, &vertexFacesPointers, &faceHist[0], &faceHist[1], &faceAreas, &ownerBits})
		b->Release();
	for (cl_kernel k: {kProjectMeshDepth, kProjectMeshFace, kProjectMeshOwners, kComputeFaceNormal, kComputeSmoothnessGradient, kFaceHistogram, kReduceFaceAreasPair})
		if (k)
			clReleaseKernel(k);
	if (program)
		clReleaseProgram(program);
	if (queue)
		clReleaseCommandQueue(queue);
	scene.mesh.ReleaseExtra();
}

cl_kernel MeshRefineCL::Kernel(const char* name)
{
	cl_int err;
	cl_kernel kernel = clCreateKernel(program, name, &err);
	CL_CHECK(err);
	return kernel;
}

bool MeshRefineCL::InitKernels()
{
	dev = CL::AcquireDevice();
	if (!dev || !dev->valid)
		return false;
	cl_int err;
	queue = clCreateCommandQueue(dev->context, dev->device, 0, &err);
	if (err != CL_SUCCESS) {
		VERBOSE("error: OpenCL command queue not created (%d)", err);
		queue = NULL;
		return false;
	}
	program = dev->BuildProgram(String::FormatString("-cl-std=CL1.2 -DBORDER=%d", Refine::Border), kSceneRefineCL, "mesh refinement");
	if (program == NULL)
		return false;
	kProjectMeshDepth = Kernel("ProjectMeshDepth");
	kProjectMeshFace = Kernel("ProjectMeshFace");
	kProjectMeshOwners = Kernel("ProjectMeshOwners");
	kComputeFaceNormal = Kernel("ComputeFaceNormal");
	kComputeSmoothnessGradient = Kernel("ComputeSmoothnessGradient");
	kFaceHistogram = Kernel("FaceHistogram");
	kReduceFaceAreasPair = Kernel("ReduceFaceAreasPair");
	// the budget: the free memory now less what the depth-map workers leave unused (SceneDensify.cpp)
	size_t freeDevice(0), totalDevice(0);
	CL::DeviceMemory(dev->device, freeDevice, totalDevice);
	const size_t reserve(totalDevice / 20 + ((size_t)64 << 20));
	budget = freeDevice > reserve ? freeDevice - reserve : 0;
	valid = true;
	return true;
}

bool MeshRefineCL::Account(size_t size, const char* what)
{
	if (bFailed)
		return false;
	if (allocated + size > budget) {
		VERBOSE("error: the OpenCL mesh refinement does not fit the device memory: %s needs %.1f MiB, %.1f of %.1f MiB used",
			what, (double)size/(1024*1024), (double)allocated/(1024*1024), (double)budget/(1024*1024));
		bFailed = true;
		return false;
	}
	allocated += size;
	return true;
}

bool MeshRefineCL::Ensure(Buffer& buffer, size_t size, const char* what)
{
	size = MAXF(size, sizeof(uint32_t)); // no empty buffers
	if (buffer.mem != NULL && buffer.size >= size)
		return true;
	if (size > dev->maxAlloc) {
		VERBOSE("error: the OpenCL mesh refinement needs %.1f MiB in one allocation for %s, the device allows %.1f MiB",
			(double)size/(1024*1024), what, (double)dev->maxAlloc/(1024*1024));
		bFailed = true;
		return false;
	}
	if (!Account(size, what))
		return false;
	buffer.Release();
	cl_int err;
	buffer.mem = clCreateBuffer(dev->context, CL_MEM_READ_WRITE, size, NULL, &err);
	CL_CHECK(err);
	buffer.size = size;
	return true;
}

bool MeshRefineCL::Upload(Buffer& buffer, const void* data, size_t size, const char* what)
{
	if (!Ensure(buffer, size, what))
		return false;
	// blocking: the host data may change or go out of scope right after
	if (size > 0)
		CL_CHECK(clEnqueueWriteBuffer(queue, buffer.mem, CL_TRUE, 0, size, data, 0, NULL, NULL));
	return true;
}

cl_mem MeshRefineCL::CreateImage(const Image32F& image, const char* what)
{
	ASSERT(!image.empty() && image.isContinuous());
	if ((size_t)image.cols > dev->maxImageWidth || (size_t)image.rows > dev->maxImageHeight) {
		VERBOSE("error: the OpenCL mesh refinement needs %s of %dx%d pixels, the device allows %ux%u",
			what, image.cols, image.rows, (unsigned)dev->maxImageWidth, (unsigned)dev->maxImageHeight);
		bFailed = true;
		return NULL;
	}
	if (!Account(sizeof(float)*image.total(), what))
		return NULL;
	const cl_image_format format = {CL_R, CL_FLOAT};
	cl_image_desc desc;
	memset(&desc, 0, sizeof(desc));
	desc.image_type = CL_MEM_OBJECT_IMAGE2D;
	desc.image_width = (size_t)image.cols;
	desc.image_height = (size_t)image.rows;
	cl_int err;
	cl_mem m = clCreateImage(dev->context, CL_MEM_READ_ONLY, &format, &desc, NULL, &err);
	CL_CHECK(err);
	const size_t origin[3] = {0, 0, 0}, region[3] = {(size_t)image.cols, (size_t)image.rows, 1};
	// blocking: the host image is released right after
	CL_CHECK(clEnqueueWriteImage(queue, m, CL_TRUE, origin, region, image.step, 0, image.ptr(), 0, NULL, NULL));
	return m;
}

// the arguments in order, then one work-item per item (groups of 64, the wave size of GCN)
template <typename... Args>
void MeshRefineCL::Launch(cl_kernel kernel, size_t numItems, const Args&... args)
{
	ASSERT(numItems > 0);
	cl_uint idx(0);
	const cl_int errs[] = {clSetKernelArg(kernel, idx++, sizeof(Args), &args)...};
	for (const cl_int err: errs)
		CL_CHECK(err);
	const size_t local(64), global((numItems + local - 1) / local * local);
	CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &global, &local, 0, NULL, NULL));
}

size_t MeshRefineCL::DeviceMemoryEstimate(unsigned nScales, float fScaleStep) const
{
	const bool bGrad(OPTREFINE::nImageGradient == 0 || OPTREFINE::nImageGradient == 2);
	double bytes(0), maxArea(0);
	for (const Image& imageData: images) {
		if (!imageData.IsValid())
			continue;
		// the size PrepareRefineImage loads the image at, then each scale's
		unsigned level(nResolutionLevel);
		const unsigned imageSize(imageData.RecomputeMaxResolution(level, nMinResolution));
		const double s((double)imageSize / MAXF(imageData.width, imageData.height));
		const double area((double)imageData.width*s * (double)imageData.height*s);
		for (unsigned nScale=0; nScale<nScales; ++nScale) {
			const double scale(POWI((double)fScaleStep, (int)(nScales-nScale-1)));
			bytes += area*scale*scale * sizeof(float) * (bGrad ? 3 : 1);
		}
		bytes += area * (sizeof(FIndex) + sizeof(uint8_t)); // face map and keep-mask at the finest scale
		maxArea = MAXF(maxArea, area);
	}
	// the scratch of the largest view (depth bits 4, mask 1, direction bits 4, imageAB 4, sums 4, depth 4 bytes)
	bytes += maxArea * 21;
	bytes += (maxArea / (16*16) + 1) * 2*sizeof(float) * NumDirections();
	// the input mesh during the preparation of the first scale: vertices, faces, the face histograms and areas
	bytes += (double)scene.mesh.vertices.size() * sizeof(Vertex) +
		(double)scene.mesh.faces.size() * (sizeof(Face) + 2*sizeof(uint32_t) + sizeof(uint16_t));
	return (size_t)bytes;
}

// the host half of a scale's images (MeshRefineCUDA::PrepareImages)
bool MeshRefineCL::PrepareImages(float scale, float sigma)
{
	hostViews.Resize(images.GetSize());
	#ifdef MESHCLOPT_USE_OPENMP
	bool bAbort(false);
	#pragma omp parallel for
	for (int_t ID=0; ID<(int_t)images.GetSize(); ++ID) {
		#pragma omp flush (bAbort)
		if (bAbort)
			continue;
		const uint32_t idxImage((uint32_t)ID);
	#else
	FOREACH(idxImage, images) {
	#endif
		const Image& imageData = images[idxImage];
		HostView& host = hostViews[idxImage];
		host.image.release();
		if (!imageData.IsValid())
			continue;
		Image imageCopy(imageData);
		if (!PrepareRefineImage(imageCopy, scene.platforms, nResolutionLevel, nMinResolution, scale, sigma, host.image)) {
			#ifdef MESHCLOPT_USE_OPENMP
			bAbort = true;
			#pragma omp flush (bAbort)
			continue;
			#else
			return false;
			#endif
		}
		if (OPTREFINE::nImageGradient == 0 || OPTREFINE::nImageGradient == 2)
			ComputeRefineImageGradient(host.image, host.imageGrad[0], host.imageGrad[1]);
		PrepareRefineImageMask(imageCopy, scene.platforms, host.image.size(), host.keepMask);
		host.width = imageCopy.width;
		host.height = imageCopy.height;
		host.camera = imageCopy.camera;
	}
	#ifdef MESHCLOPT_USE_OPENMP
	if (bAbort)
		return false;
	#endif
	return true;
}

void MeshRefineCL::PrefetchImages(float scale, float sigma)
{
	ASSERT(!prefetchPending);
	prefetchScale = scale;
	prefetchSigma = sigma;
	prefetchResult = false;
	prefetchPending = prefetchThread.start(PrefetchWorker, this);
}
void* STCALL MeshRefineCL::PrefetchWorker(void* pData)
{
	MeshRefineCL& refine = *(MeshRefineCL*)pData;
	#ifdef MESHCLOPT_USE_OPENMP
	// half the cores for this thread's team (see MeshRefineCUDA::PrefetchWorker)
	omp_set_num_threads(MAXF(1, omp_get_num_procs()/2));
	#endif
	refine.prefetchResult = refine.PrepareImages(refine.prefetchScale, refine.prefetchSigma);
	return NULL;
}

bool MeshRefineCL::InitImages(float scale, float sigma)
{
	bool bPrepared(false);
	if (prefetchPending) {
		prefetchThread.join();
		prefetchPending = false;
		bPrepared = (prefetchScale == scale && prefetchSigma == sigma && prefetchResult);
	}
	if (!bPrepared && !PrepareImages(scale, sigma))
		return false;
	return UploadImages();
}

// the device half: the images of the new scale (the previous scale's released), the face maps and the
// keep-masks, the per-pixel scratch of the largest view, and the working size and camera PrepareImages()
// derived applied to the scene's Image
bool MeshRefineCL::UploadImages()
{
	ASSERT(hostViews.GetSize() == images.GetSize());
	views.Resize(images.GetSize());
	Image8U::Size maxSize(0,0);
	FOREACH(idxImage, views) {
		View& view = views[idxImage];
		view.ReleaseImages();
		HostView& host = hostViews[idxImage];
		if (host.image.empty())
			continue;
		Image& imageData = images[idxImage];
		imageData.ReleaseImage();
		imageData.width = host.width;
		imageData.height = host.height;
		imageData.camera = host.camera;
		Image8U::Size& size(view.size);
		size = host.image.size();
		if ((view.image = CreateImage(host.image, "an image")) == NULL)
			return false;
		host.image.release();
		if (OPTREFINE::nImageGradient == 0 || OPTREFINE::nImageGradient == 2) {
			for (int i=0; i<2; ++i) {
				ASSERT(host.imageGrad[i].size() == size);
				if ((view.imageGrad[i] = CreateImage(host.imageGrad[i], "an image gradient")) == NULL)
					return false;
				host.imageGrad[i].release();
			}
		}
		const size_t area((size_t)size.area());
		if (!Ensure(view.faceMap, sizeof(FIndex)*area, "a face map"))
			return false;
		view.keepMaskValid = !host.keepMask.empty();
		if (view.keepMaskValid) {
			Image8U keepBytes;
			host.keepMask.copyTo(keepBytes);
			ASSERT(keepBytes.isContinuous());
			if (!Upload(view.keepMask, keepBytes.ptr(), keepBytes.total(), "a keep-mask"))
				return false;
			host.keepMask.release();
		}
		if (maxSize.width < size.width)
			maxSize.width = size.width;
		if (maxSize.height < size.height)
			maxSize.height = size.height;
	}
	const size_t area(maxSize.area());
	if (!Ensure(projDepth, sizeof(uint32_t)*area, "the depth bits") ||
		!Ensure(mask, sizeof(uint8_t)*area, "the warp mask") ||
		!Ensure(dirBits, sizeof(uint32_t)*area, "the direction bits") ||
		!Ensure(imageAB, sizeof(float)*area, "the warped image") ||
		!Ensure(gradSum, sizeof(float)*area, "the photometric sums") ||
		!Ensure(depthA, sizeof(float)*area, "the reference depth map"))
		return false;
	// one slot per 16x16 block of the window-statistics grid per pair-direction (an upper bound, see CUDA)
	const size_t maxBlocks(((size_t)maxSize.width + 15)/16 * (((size_t)maxSize.height + 15)/16));
	if (!Ensure(statsBlockSums, sizeof(float)*2*maxBlocks*NumDirections(), "the window statistics"))
		return false;
	iteration = 0;
	nScale = 0;
	return true;
}

// extract array of triangles incident to each vertex (MeshRefineCUDA::ListVertexFacesPre)
void MeshRefineCL::ListVertexFacesPre()
{
	scene.mesh.EmptyExtra();
	scene.mesh.ListIncidentFaces();
	Upload(faces, scene.mesh.faces.GetData(), sizeof(Face)*scene.mesh.faces.size(), "the faces");
}
// the adjacency of the final mesh of the scale (MeshRefineCUDA::ListVertexFacesPost) and the terms
void MeshRefineCL::ListVertexFacesPost()
{
	scene.mesh.ListIncidentVertices();
	scene.mesh.ListBoundaryVertices();
	ASSERT(!scene.mesh.vertices.IsEmpty() && scene.mesh.vertices.GetSize() == scene.mesh.vertexVertices.GetSize());
	const size_t numVertices(scene.mesh.vertices.GetSize());
	ASSERT(scene.mesh.vertexFaces.GetSize() == numVertices);
	Unsigned32Arr _vertexVerticesCont(0, numVertices*6);
	Unsigned32Arr _vertexVerticesSizes(0, numVertices);
	Unsigned32Arr _vertexVerticesPointers(0, numVertices);
	Unsigned8Arr _vertexBoundary(0, numVertices);
	Unsigned32Arr _vertexFacesCont(0, scene.mesh.faces.GetSize()*3);
	Unsigned32Arr _vertexFacesSizes(0, numVertices);
	Unsigned32Arr _vertexFacesPointers(0, numVertices);
	uint32_t lastPosition(0), lastFacePosition(0);
	FOREACH(idxV, scene.mesh.vertices) {
		const Mesh::VertexIdxArr& verts = scene.mesh.vertexVertices[idxV];
		ASSERT(!verts.IsEmpty());
		_vertexVerticesCont.Join(verts.GetData(), verts.GetSize());
		_vertexVerticesSizes.Insert(verts.GetSize());
		_vertexVerticesPointers.Insert(lastPosition); lastPosition += verts.GetSize();
		_vertexBoundary.Insert(scene.mesh.vertexBoundary[idxV] ? 1 : 0);
		const Mesh::FaceIdxArr& vfaces = scene.mesh.vertexFaces[idxV];
		ASSERT(!vfaces.IsEmpty());
		_vertexFacesCont.Join(vfaces.GetData(), vfaces.GetSize());
		_vertexFacesSizes.Insert(vfaces.GetSize());
		_vertexFacesPointers.Insert(lastFacePosition); lastFacePosition += vfaces.GetSize();
	}
	const auto upload = [&](Buffer& buffer, const auto& arr, const char* what) {
		return Upload(buffer, arr.data(), sizeof(arr[0])*arr.size(), what);
	};
	if (!upload(vertexVerticesCont, _vertexVerticesCont, "the vertex neighbors") ||
		!upload(vertexVerticesSizes, _vertexVerticesSizes, "the vertex valences") ||
		!upload(vertexVerticesPointers, _vertexVerticesPointers, "the vertex neighbor offsets") ||
		!upload(vertBoundary, _vertexBoundary, "the boundary flags") ||
		!upload(vertexFacesCont, _vertexFacesCont, "the vertex faces") ||
		!upload(vertexFacesSizes, _vertexFacesSizes, "the vertex face counts") ||
		!upload(vertexFacesPointers, _vertexFacesPointers, "the vertex face offsets"))
		return;
	const TermsLayout layout(numVertices);
	if (!Ensure(terms, sizeof(float)*layout.size, "the terms"))
		return;
	termsHost.resize(layout.size);
}

// upload the current vertices and rasterize the mesh into every view (MeshRefineCUDA::ListCameraFaces); the
// faces are the ones ListVertexFacesPre() uploaded
void MeshRefineCL::ListCameraFaces(bool bOwnerBits)
{
	ASSERT(views.size() == images.size()); // InitImages() prepared the views
	ASSERT(faces.size >= sizeof(Face)*scene.mesh.faces.size());
	if (!Upload(vertices, scene.mesh.vertices.GetData(), sizeof(Vertex)*scene.mesh.vertices.size(), "the vertices"))
		return; // Failed()
	if (bOwnerBits && !Ensure(ownerBits, sizeof(uint32_t)*OwnerWords()*images.size(), "the owner bits"))
		return;
	FOREACH(idxImage, images) {
		const Image& imageData = images[idxImage];
		if (imageData.IsValid())
			ProjectMesh(imageData.camera, views[idxImage].size, idxImage, bOwnerBits);
	}
}

// pass 1 elects per pixel the nearest depth, pass 2 the lowest face id at that depth, pass 3 the owner bits
// (see SceneRefineCL.cl); the face map is preset to NO_ID so that no pixel carries the view's previous
// rasterization forward. No depth map is kept: the kernels that need a pixel's depth recompute it from its face
void MeshRefineCL::ProjectMesh(const Camera& camera, const Image8U::Size& size, uint32_t idxImage, bool bOwnerBits)
{
	View& view = views[idxImage];
	const size_t area((size_t)size.area());
	ASSERT(area > 0 && projDepth.size >= sizeof(uint32_t)*area && view.faceMap.size >= sizeof(FIndex)*area);
	const cl_uint noDepth(0xFFFFFFFFu), noFace(NO_ID), zero(0);
	CL_CHECK(clEnqueueFillBuffer(queue, projDepth.mem, &noDepth, sizeof(noDepth), 0, sizeof(uint32_t)*area, 0, NULL, NULL));
	CL_CHECK(clEnqueueFillBuffer(queue, view.faceMap.mem, &noFace, sizeof(noFace), 0, sizeof(FIndex)*area, 0, NULL, NULL));
	const ClCamera cam(MakeCLCamera(camera, size));
	const cl_uint numFaces((cl_uint)scene.mesh.faces.GetSize());
	ASSERT(numFaces > 0);
	Launch(kProjectMeshDepth, numFaces, vertices.mem, faces.mem, projDepth.mem, cam, numFaces);
	Launch(kProjectMeshFace, numFaces, vertices.mem, faces.mem, projDepth.mem, view.faceMap.mem, cam, numFaces);
	if (bOwnerBits) {
		const size_t numWords(OwnerWords());
		ASSERT(ownerBits.size >= sizeof(uint32_t)*numWords*(idxImage+1));
		CL_CHECK(clEnqueueFillBuffer(queue, ownerBits.mem, &zero, sizeof(zero), sizeof(uint32_t)*numWords*idxImage, sizeof(uint32_t)*numWords, 0, NULL, NULL));
		Launch(kProjectMeshOwners, numFaces, vertices.mem, faces.mem, view.faceMap.mem, ownerBits.mem, (cl_uint)(numWords*idxImage), cam, numFaces);
	}
}

// for each face the one projected area the preparation and the decimation both read
// (MeshRefineCUDA::ListFaceAreas): per pair the rasterized pixel counts of its two views and their
// per-face min folded into the max over the pairs, on the device; only the reduced areas come down
void MeshRefineCL::ListFaceAreas(Mesh::AreaArr& maxAreas)
{
	ASSERT(maxAreas.IsEmpty());
	const FIndex numFaces(scene.mesh.faces.GetSize());
	maxAreas.Resize(numFaces);
	maxAreas.Memset(0);
	const size_t histBytes(sizeof(uint32_t)*numFaces);
	if (!Ensure(faceHist[0], histBytes, "the face histograms") ||
		!Ensure(faceHist[1], histBytes, "the face histograms") ||
		!Ensure(faceAreas, sizeof(uint16_t)*(size_t)numFaces, "the face areas"))
		return; // Failed(): the caller gives up after the preparation
	const cl_uint zero(0);
	const cl_ushort zero16(0);
	CL_CHECK(clEnqueueFillBuffer(queue, faceAreas.mem, &zero16, sizeof(zero16), 0, sizeof(uint16_t)*numFaces, 0, NULL, NULL));
	const cl_mem histA(faceHist[0].mem), histB(faceHist[1].mem);
	const auto histogram = [&](uint32_t idxImage, cl_mem hist) {
		const View& view = views[idxImage];
		CL_CHECK(clEnqueueFillBuffer(queue, hist, &zero, sizeof(zero), 0, histBytes, 0, NULL, NULL));
		const cl_uint numPixels((cl_uint)view.size.area());
		Launch(kFaceHistogram, numPixels, view.faceMap.mem, hist, numPixels);
	};
	std::vector<PairIdx> sortedPairs(pairs.GetData(), pairs.GetData()+pairs.GetSize());
	std::sort(sortedPairs.begin(), sortedPairs.end(), [](const PairIdx& a, const PairIdx& b) {
		return a.i != b.i ? a.i < b.i : a.j < b.j;
	});
	uint32_t idxImageA(NO_ID);
	const cl_uint nFaces(numFaces);
	for (const PairIdx& pair: sortedPairs) {
		ASSERT(pair.i < pair.j);
		if (pair.i != idxImageA)
			histogram(idxImageA = pair.i, histA);
		histogram(pair.j, histB);
		Launch(kReduceFaceAreasPair, numFaces, histA, histB, faceAreas.mem, nFaces);
	}
	CL_CHECK(clEnqueueReadBuffer(queue, faceAreas.mem, CL_TRUE, 0, sizeof(uint16_t)*numFaces, maxAreas.GetData(), 0, NULL, NULL));
}

// compute face normals
void MeshRefineCL::ComputeNormalFaces()
{
	const FIndex numFaces(scene.mesh.faces.GetSize());
	if (!Ensure(faceNormals, sizeof(Point3f)*numFaces, "the face normals"))
		return;
	Launch(kComputeFaceNormal, numFaces, vertices.mem, faces.mem, faceNormals.mem, (cl_uint)numFaces);
}

// the Laplacian and the bi-Laplacian of every vertex into the terms (MeshRefineCUDA::ComputeSmoothnessGradient)
void MeshRefineCL::ComputeSmoothnessGradient(uint32_t numVertices)
{
	const TermsLayout layout(numVertices);
	ASSERT(terms.size >= sizeof(float)*layout.size);
	// the fields are addressed by their float offsets into the terms (sub-buffers would need aligned offsets)
	Launch(kComputeSmoothnessGradient, numVertices, vertices.mem, (cl_uint)0, vertexVerticesCont.mem, vertexVerticesSizes.mem, vertexVerticesPointers.mem,
		vertBoundary.mem, terms.mem, (cl_uint)layout.lap, (cl_uint)numVertices, (cl_uint)0);
	Launch(kComputeSmoothnessGradient, numVertices, terms.mem, (cl_uint)layout.lap, vertexVerticesCont.mem, vertexVerticesSizes.mem, vertexVerticesPointers.mem,
		vertBoundary.mem, terms.mem, (cl_uint)layout.bilap, (cl_uint)numVertices, (cl_uint)1);
}

// score mesh using photo-consistency (MeshRefineCUDA::ScoreMesh): so far only the terms that need no
// image, the face normals and the two smoothness terms; the photometric evaluation is not ported yet
bool MeshRefineCL::ScoreMesh(MeshRefineStep::Terms& /*out*/)
{
	if (bFailed)
		return false;
	ComputeNormalFaces();
	ComputeSmoothnessGradient(scene.mesh.vertices.GetSize());
	CL_CHECK(clFinish(queue));
	VERBOSE("error: the photometric evaluation of the OpenCL mesh refinement is not implemented yet");
	return false;
}
/*----------------------------------------------------------------*/



// S T R U C T S ///////////////////////////////////////////////////

// optimize mesh using photo-consistency: the OpenCL twin of Scene::RefineMeshCUDA (SceneRefineCUDA.cpp), the
// same validation and loop; false (reported) if the device is missing, the refinement does not fit its memory or
// a step is not ported yet, and the caller falls back to the CPU
bool Scene::RefineMeshCL(unsigned nResolutionLevel, unsigned nMinResolution, unsigned nMaxViews,
						 float fDecimateMesh, unsigned nCloseHoles, unsigned nEnsureEdgeSize, unsigned nMaxFaceArea,
						 unsigned nScales, float fScaleStep, unsigned nAlternatePair, float fRegularityWeight, float fRatioRigidityElasticity,
						 float fThPlanarVertex)
{
	if (nScales == 0)
		return true;
	if (!CheckPinholeOnly(_T("the mesh refinement")))
		return false;
	if (!(fRegularityWeight >= 0 && fRegularityWeight*MeshRefineStep::StepMax <= 1.f)) {
		VERBOSE("error: --regularity-weight %g is outside [0, %g]: one full step of the"
			" regularization term must not amplify the Laplacian it is applied to"
			" (explicit-flow stability)",
			fRegularityWeight, 1.f/MeshRefineStep::StepMax);
		return false;
	}
	if (OPTREFINE::nImageGradient < 0 || OPTREFINE::nImageGradient > 3) {
		VERBOSE("error: image gradient stencil %d is not implemented (0 - 3x5 separable, 1 - central, 2 - Sobel, 3 - bilinear interpolant derivative)", OPTREFINE::nImageGradient);
		return false;
	}
	if (fThPlanarVertex > 0) {
		VERBOSE("error: planar-vertex removal (--planar-vertex-ratio) is not implemented on the OpenCL backend");
		return false;
	}

	bool bGeneratedPointcloud(false);
	if (pointcloud.IsEmpty() && !ImagesHaveNeighbors()) {
		SampleMeshWithVisibility();
		bGeneratedPointcloud = true;
	}

	MeshRefineCL refine(*this, nAlternatePair, fRegularityWeight, nResolutionLevel, nMinResolution, nMaxViews);
	if (bGeneratedPointcloud)
		pointcloud.Release();
	if (!refine.IsValid())
		return false;

	// everything the refinement will hold on the device, checked before any work
	{
		const size_t estimate(refine.DeviceMemoryEstimate(nScales, fScaleStep));
		VERBOSE("OpenCL mesh refinement: %.2f GB of device memory estimated, %.2f GB available",
			(double)estimate/(1024*1024*1024), (double)refine.DeviceMemoryBudget()/(1024*1024*1024));
		if (estimate > refine.DeviceMemoryBudget()) {
			VERBOSE("error: the OpenCL mesh refinement does not fit the device memory");
			return false;
		}
	}

	const auto ScaleOf = [&](unsigned s) { return POWI(fScaleStep, nScales-s-1); };
	const auto SigmaOf = [&](unsigned s) { return 0.09f*POWI(2.f, nScales-s)+0.15f; };
	for (unsigned nScale=0; nScale<nScales; ++nScale) {
		DEBUG_ULTIMATE("Refine mesh at: %.2f image scale", ScaleOf(nScale));
		if (!refine.InitImages(ScaleOf(nScale), SigmaOf(nScale)))
			return false;
		if (nScale+1 < nScales)
			refine.PrefetchImages(ScaleOf(nScale+1), SigmaOf(nScale+1));
		refine.nScale = nScale;

		refine.ListVertexFacesPre();
		if (refine.Failed())
			return false;

		PrepareRefineMesh(refine, nMaxFaceArea, nScale == 0 ? fDecimateMesh : 1.f, nCloseHoles, nEnsureEdgeSize);
		if (refine.Failed())
			return false;

		refine.ListVertexFacesPost();
		if (refine.Failed())
			return false;

		#if TD_VERBOSE != TD_VERBOSE_OFF
		if (VERBOSITY_LEVEL > 2)
			mesh.Save(MAKE_PATH(String::FormatString("MeshRefine%u.ply", nScales-nScale-1)));
		#endif

		const int cap((int)MeshRefineStep::Budget(nScale));
		const bool bAlternating(nAlternatePair == 1);

		MeshRefineStep stepper;
		stepper.Reset(mesh.vertices.GetSize());

		bool bFailed(false);
		GET_LOGCONSOLE().Pause();

		const auto RunEvaluation = [&](float rho) -> MeshRefineStep::Action {
			refine.iteration = stepper.GetNumEvaluated();
			MeshRefineStep::Terms terms;
			if (!refine.ScoreMesh(terms)) {
				GET_LOGCONSOLE().Play();
				bFailed = true;
				return MeshRefineStep::STOP;
			}
			if (refine.S < 0) {
				VERBOSE("error: no image pair overlap at scale %u: mesh refinement aborted", nScale);
				GET_LOGCONSOLE().Play();
				bFailed = true;
				return MeshRefineStep::STOP;
			}
			#ifdef _DEBUG
			FOREACH(v, mesh.vertices) {
				ASSERT(ISFINITE(terms.photoGrad[v]));
				ASSERT(ISFINITE(terms.photoCount[v]));
				ASSERT(ISFINITE(terms.footprint[v]));
				ASSERT(ISFINITE(terms.lap[v]));
				ASSERT(ISFINITE(terms.bilap[v]));
			}
			#endif
			terms.rigidity = rho;
			terms.regularityWeight = refine.weightRegularity;
			terms.alternating = bAlternating;
			MeshRefineStep::Stats stats;
			const MeshRefineStep::Action action(stepper.Evaluate(terms, mesh.vertices, stats));
			DEBUG_EXTRA("\t%2d. S: %.5f (%+.2e)\tstep: %.3fpx\tmed: %.3fpx\tv: %5u\t%s",
				(int)stepper.GetNumEvaluated(), stats.S, stats.relChange, stats.step, stats.medianPx, 0u, stats.accepted ? "acc" : "rej");
			return action;
		};

		// Phase A: caller's rigidity/elasticity ratio
		{
			Util::Progress progress(_T("Processed iterations"), cap);
			for (int idx=0; idx<cap; ++idx) {
				const MeshRefineStep::Action action(RunEvaluation(fRatioRigidityElasticity));
				progress.display(idx+1);
				if (action == MeshRefineStep::STOP)
					break;
			}
			progress.close();
		}
		if (bFailed)
			return false;

		// Phase B: pure elasticity; eta and the S references carry over, the budget is the stepper's
		const int capB((int)stepper.BeginSecondPhase());
		{
			Util::Progress progress(_T("Processed iterations"), capB);
			for (int idx=0; idx<capB; ++idx) {
				const MeshRefineStep::Action action(RunEvaluation(1.f));
				progress.display(idx+1);
				if (action == MeshRefineStep::STOP)
					break;
			}
			progress.close();
		}
		if (bFailed)
			return false;

		GET_LOGCONSOLE().Play();

		#if TD_VERBOSE != TD_VERBOSE_OFF
		if (VERBOSITY_LEVEL > 2)
			mesh.Save(MAKE_PATH(String::FormatString("MeshRefined%u.ply", nScales-nScale-1)));
		#endif
	}

	if (OPTREFINE::fSimplifyTolerance > 0) {
		SimplifyRefinedMesh(refine, OPTREFINE::fSimplifyTolerance);
		if (refine.Failed())
			return false;
	}
	return true;
} // RefineMeshCL
/*----------------------------------------------------------------*/

#pragma pop_macro("VERBOSE")

#endif // _USE_OPENCL
