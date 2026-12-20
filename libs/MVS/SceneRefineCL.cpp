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
// return the memory of released objects only lazily (see PatchMatchCL.cpp): the winsys keeps a released buffer
// for an allocation of at most its size (down to two thirds of it), so a buffer that grows leaves its old self
// resident. Hence the slots and the per-pixel scratch are sized for the finest scale from the start.
// The views' face maps and images live in two pools of slots: each pass over the views (the face
// areas of the preparation, the pair-directions of an evaluation) lists beforehand the order it needs the views in,
// a view missing from a pool is rasterized (face map) or uploaded from the host (image) when needed, into the slot
// whose view is needed again last (Belady). Rasterizing is deterministic, so a view rasterized twice gets the same
// face map, and with a slot per view every view is rasterized once per pass and uploaded once per scale, as with
// resident views. The slots are sized for the largest view at the finest scale; how many there are follows from
// the budget once a scale's mesh is prepared (GrowPools), at least two of each (a pair-direction holds both views).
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
		Image8U::Size finestSize; // the size at the finest scale (FinestSize), what the slots and the scratch are sized for
		Buffer keepMask; // one byte per pixel (non-zero = keep), only when the view has a mask (keepMaskValid)
		bool keepMaskValid = false;
	};
	// a slot of the image pool: a view's image2d_t CL_R/CL_FLOAT like the CPU's View::image, bilinearly filtered by the
	// sampler of the kernels, and its x/y derivatives (ComputeRefineImageGradient, stencil modes 0 and 2 only), in the
	// top-left corner of images of the slot size; the kernels take the view's size from its camera, and sample it at
	// least BORDER-0.5 pixels inside (ImageMeshWarp's border rule), so they never read past the view
	struct ImageSlot {
		cl_mem image = NULL;
		cl_mem imageGrad[2] = {NULL, NULL};
		void Release() {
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
	// which view each slot of a pool holds (NO_ID none) and the position of that view's next access in the running
	// pass (SIZE_MAX none), and per view its slot (NO_ID none)
	struct SlotPool {
		std::vector<uint32_t> slotViews;
		std::vector<size_t> slotNext;
		std::vector<uint32_t> viewSlots;
		uint32_t NumSlots() const { return (uint32_t)slotViews.size(); }
		// more slots, empty
		void Grow(uint32_t numSlots);
		// every slot empty
		void Clear(size_t numViews);
		// a new pass: a held view is next needed at its first access of the pass
		void Restart(const std::vector<size_t>& firstUse);
		// the slot of view idxImage for an access whose next one is nextUse: the view's slot, or (bLoad) the slot
		// that is free or whose view is needed again last (the lower view on a tie), now the view's
		uint32_t Acquire(uint32_t idxImage, size_t nextUse, bool& bLoad);
	};
	// the order a pass needs the views in, for each access the position of the same view's next one, and per view
	// its first access (SIZE_MAX none)
	struct ViewAccesses {
		std::vector<uint32_t> views;
		std::vector<size_t> nextUse, firstUse;
		size_t pos = 0;
		void Plan(size_t numViews);
		// the next access, which must be view idxImage: the position of the view's access after it
		size_t Next(uint32_t idxImage) { ASSERT(pos < views.size() && views[pos] == idxImage); return nextUse[pos++]; }
	};

public:
	MeshRefineCL(Scene& _scene, unsigned _nAlternatePair=true, float _weightRegularity=1.5f, unsigned _nResolutionLevel=0, unsigned _nMinResolution=640, unsigned nMaxViews=8);
	~MeshRefineCL();

	bool IsValid() const { return valid && !pairs.IsEmpty(); }
	// an allocation exceeded the budget (reported): nothing is computed any more
	bool Failed() const { return bFailed; }

	bool InitKernels();
	// the device memory the refinement needs (two slots of each pool, the keep-masks of the views that may have one
	// (MayHaveKeepMask) at the finest size, the per-pixel scratch and the window statistics of the finest scale, and
	// the meshes as FirstMeshBytes() counts them with the prepared mesh of EstimatePreparedMesh(); the arguments are
	// those of the first scale's PrepareRefineMesh, its image scale and the image areas of the scales relative to it),
	// and the budget it may use (the free memory less a twentieth of the device and 64MB, as the depth-map workers).
	// The meshes are an estimate: the allocations are checked again against the budget, after each scale's
	// preparation (GrowPools) and when they are made, and the refinement fails then (Failed()); what the budget
	// leaves goes to the pools (UploadImages, GrowPools)
	size_t DeviceMemoryEstimate(uint32_t maxFaceArea, float fDecimate, float scale, const std::vector<float>& areas);
	// the faces and vertices of the first scale's prepared mesh (preparedFaces, preparedVertices), estimated from the
	// input mesh's projected area before the preparation: PrepareRefineMesh grades the faces to about maxArea/2 px2
	// in their tightest pair (--adaptive-face-size, the default), so their count follows that area, not the input's
	// face count. The area is SampleSeenFaceArea's (the min over the two images of a pair, the max over the pairs, a
	// face counted in an image when it projects in front of the camera with its centroid inside), summed over a
	// stride sample of all faces at the first scale's image size, without the rasterized seen test the preparation
	// adds; ETH3D (--max-face-area 16, --resolution-level 1) gave 1.20 (pipes, facade) and 1.22 (courtyard) prepared
	// faces per maxArea/2 px2 of it, whose inputs have 1.3, 2.0 and 2.9 faces per px2 (task 33g7). The vertices
	// follow the input's ratio to the faces. Bounded by what the decimation and one subdivision can give
	void EstimatePreparedMesh(uint32_t maxArea, float fDecimate, float scale);
	// the bytes of the mesh buffers from the first preparation on: the preparation's at the input's size (vertices,
	// outcodes, faces, face histograms and areas) and what the first scale's prepared mesh (preparedFaces/Vertices)
	// and the next scales' (each grown by its ratio, as GrowPools reserves them) add beside them
	size_t FirstMeshBytes(const std::vector<float>& ratios) const;
	size_t DeviceMemoryBudget() const { return budget; }
	size_t DeviceMemoryAllocated() const { return allocated; }

	// the size of a view at the finest scale (scale 1): the size PrepareRefineImage loads the image at
	Image8U::Size FinestSize(const Image& imageData) const;
	// whether PrepareRefineImageMask may give the view a keep-mask (DepthEstimatorBase::ImportIgnoreMask): the image
	// is undistorted on read, or a mask label is ignored and the view has a mask (in the scene or as a file)
	static bool MayHaveKeepMask(const Image& imageData);
	// the images of a scale; areas: the image area of this scale and of each next one relative to this one (1 first)
	bool InitImages(float scale, float sigma, const std::vector<float>& areas);
	void PrefetchImages(float scale, float sigma);
	bool PrepareImages(float scale, float sigma, HostViewsArr& hosts);
	bool UploadImages();
	// more slots in the pools, from what the budget leaves after this scale's mesh and what the next scales' meshes
	// may add (their area relative to this scale's, scaleAreas): the face maps two thirds of the slots, the images
	// one third (a missing face map costs about four times a missing image), each at most one per
	// valid view, the pools together never past the budget less that reserve; reported in the log. false (reported,
	// Failed()) if the reserve does not fit beside what is allocated already
	bool GrowPools();
	// one more image slot (its image, and its gradients in the stencil modes 0 and 2)
	bool AddImageSlot();
	// per buffer sized for the mesh its size now and the bytes a mesh of these counts needs in it
	// the buffers of a mesh (current size, need); bOrdered: with the spatial face order (the prepared meshes)
	std::vector<std::pair<size_t,size_t>> MeshBuffers(size_t numFaces, size_t numVertices, size_t numAdjacent, size_t numIncident, bool bOrdered = true) const;
	// the bytes these buffers add if they grow to their need times each ratio in turn (a growing buffer leaves its
	// old self allocated, see the class note)
	static size_t MeshGrowth(std::vector<std::pair<size_t,size_t>> buffers, const std::vector<float>& ratios);
	// the slots of each pool the budget leaves room for, with `reserve` bytes kept free: the images a third of the
	// slots, the face maps the rest, each at most one per valid view (the slots there are now count as room)
	void PoolSlots(size_t reserve, uint32_t& numFaceMaps, uint32_t& numImages) const;

	void ListVertexFacesPre();
	void ListVertexFacesPost();
	void ListCameraFaces();
	// rasterize the mesh into one view's face map (the three passes of SceneRefineCL.cl), and its owner bits if wanted
	void ProjectMesh(uint32_t idxImage, cl_mem faceMap, bool bOwnerBits);
	uint32_t NumValidViews() const;
	// forget every face map (the vertices changed)
	void ReleaseFaceMaps();
	// the face map of an access whose next one is nextUse: the view's slot, or the view rasterized into the slot
	// SlotPool::Acquire picks, with its owner bits if wanted
	cl_mem AcquireFaceMap(uint32_t idxImage, size_t nextUse, bool bOwnerBits);
	// the face map of a view the pool holds
	cl_mem FaceMap(uint32_t idxImage) const { ASSERT(faceMapPool.viewSlots[idxImage] != NO_ID); return faceMaps[faceMapPool.viewSlots[idxImage]].mem; }
	// the images of an access whose next one is nextUse: the view's slot, or the view uploaded from the host into
	// the slot SlotPool::Acquire picks
	void AcquireImage(uint32_t idxImage, size_t nextUse);
	// the images of a view the pool holds
	const ImageSlot& ImageOf(uint32_t idxImage) const { ASSERT(imagePool.viewSlots[idxImage] != NO_ID); return imageSlots[imagePool.viewSlots[idxImage]]; }
	void ListFaceAreas(Mesh::AreaArr& maxAreas);
	void ComputeNormalFaces();
	bool ScoreMesh(MeshRefineStep::Terms& terms);
	void ProcessPair(uint32_t idxImageA, uint32_t idxImageB, uint32_t& numSlots, uint32_t dirBit);
	// enqueue the owner list of a reference view (its owner bits are set), and the read of its length if wanted
	void ListOwners(uint32_t idxImageA, uint32_t* pCount);
	void AccumulateView(uint32_t idxImageA);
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
	// a zero-filled image of the slot size, counted against the budget; NULL (reported, Failed()) if it does not fit
	cl_mem CreateSlotImage(const char* what);
	// the bytes of one slot of each pool
	size_t FaceMapSlotBytes() const { return sizeof(FIndex)*slotSize.area(); }
	size_t ImageSlotBytes() const { return sizeof(float)*slotSize.area()*NumImagePlanes(); }
	static uint32_t NumImagePlanes() { return OPTREFINE::nImageGradient == 0 || OPTREFINE::nImageGradient == 2 ? 3u : 1u; }
	bool Account(size_t size, const char* what);
	template <typename... Args>
	void SetArgs(cl_kernel kernel, const Args&... args);
	// one work-item per item, in groups of 64 (the wave size of GCN)
	template <typename... Args>
	void Launch(cl_kernel kernel, size_t numItems, const Args&... args);
	// numGroups work-groups of OwnerGroupSize work-items (the owner-list kernels and ReduceBlockSums)
	template <typename... Args>
	void LaunchGroups(cl_kernel kernel, size_t numGroups, const Args&... args);
	// one work-item per pixel of a width x height view, in 16x4 work-groups (ImageMeshWarp, FaceDepth: 2-D ids instead of
	// an integer division per pixel, and compact blocks of A map to compact regions of B)
	template <typename... Args>
	void LaunchPixels(cl_kernel kernel, int width, int height, const Args&... args);
	// one work-item per pixel of a width x height view, in 16x16 work-groups (ComputeWindowStats)
	template <typename... Args>
	void LaunchTiles(cl_kernel kernel, int width, int height, const Args&... args);
	cl_kernel Kernel(const char* name);
	// end the GPU job: rusticl submits everything enqueued since the last flush or blocking call as one job, which
	// the GPU watchdog (amdgpu lockup_timeout, 2 s) kills if it runs longer; every view's rasterization, every
	// pair-direction and every accumulation is a job of its own (as the PatchMatch bands)
	void Flush() { CL_CHECK(clFlush(queue)); }
	// test only: the face-map and image slots OPENMVS_OPENCL_TEST_REFINE_SLOTS asks for ("faces[,images]", 0 none;
	// the images as many as the face maps if not given), at least 2 each
	static void TestSlots(uint32_t& numFaceMaps, uint32_t& numImages);
	// test only: the capacity of the big-face list OPENMVS_OPENCL_TEST_REFINE_BIGLIST asks for (0..BigListCapacity,
	// e.g. 0 or a few to take the overflow paths), else BigListCapacity
	static uint32_t TestBigListCapacity();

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
	cl_kernel kVertexOutcodes = NULL, kListFaceCandidates = NULL, kProjectMeshDepth = NULL, kProjectMeshFace = NULL, kProjectMeshOwners = NULL;
	cl_kernel kProjectMeshDepthBig = NULL, kProjectMeshFaceBig = NULL, kProjectMeshOwnersBig = NULL, kAccumulateFacePhotoBig = NULL;
	cl_kernel kComputeFaceNormal = NULL, kComputeSmoothnessGradient = NULL, kFaceHistogram = NULL, kReduceFaceAreasPair = NULL;
	cl_kernel kCountOwners = NULL, kScanViewCounts = NULL, kCompactOwners = NULL, kCountOwnerTiles = NULL, kScanOwnerTiles = NULL, kScatterOwnerTiles = NULL;
	cl_kernel kFaceDepth = NULL, kPixelRays = NULL, kImageMeshWarp = NULL, kComputeWindowStats = NULL, kAccumulateFacePhoto = NULL;
	cl_kernel kReduceBlockSums = NULL, kGatherVertexPhoto = NULL;
	static constexpr size_t OwnerGroupSize = 256; // GROUP_SIZE of SceneRefineCL.cl
	static constexpr uint32_t MaxTileBuckets = 4096; // MAX_TILE_BUCKETS of SceneRefineCL.cl
	// the work-groups counting and compacting one view's owner bits, and sorting its owner list by tile, each its
	// own consecutive part (two per compute unit of the 550X)
	static constexpr uint32_t OwnerParts = 16, SortChunks = 16;
	bool valid = false;
	// device memory: the budget, what was allocated so far (never decreased, see the class note), a failed allocation
	size_t budget = 0, allocated = 0;
	bool bFailed = false;
	// the first scale's prepared mesh as EstimatePreparedMesh() expects it
	size_t preparedFaces = 0, preparedVertices = 0;

	Buffer vertices, faces, faceNormals;
	// the scratch of the largest view: the rasterizer's depth bits, the warp mask, the direction bits, the
	// warped image B in A, the photometric sums, the depth map of the reference view and its rays (PixelRays)
	Buffer projDepth, mask, dirBits, imageAB, gradSum, depthA, raysA;
	// the rasterizer's list of the faces a view keeps (one word per pixel of the largest view; a longer list
	// overflows, and the passes run over all faces) and its length
	Buffer faceList, faceListCount, vertexOutcodes;
	// whether faceHist[0] holds the current faces in the spatial order ListFaceCandidates lists them in and
	// faceHist[1] their ids (SpatialFaceOrder): set for the final mesh of every scale (ListVertexFacesPost), whose
	// rasterizations are the evaluations', in the histograms ListFaceAreas needs only during the preparation (sized
	// for the input mesh, usually several times the prepared one); the meshes of the preparation are listed in id order
	bool bFacesOrdered = false;
	// the work-items of the passes over the face list (each loops over the list with this stride)
	static constexpr size_t RasterGrid = 65536;
	// the faces too large for one work-item (BIG_FACE_AREA of SceneRefineCL.cl), listed by a rasterizer pass or the
	// accumulation for their Big kernel, and their number; the list holds BigListCapacity faces (more fall back to
	// one work-item each, see ProjectMeshDepth), the Big kernels run BigGroups work-groups of 64
	Buffer bigList, bigCount;
	static constexpr size_t BigListCapacity = 65536, BigGroups = 64;
	uint32_t bigCapacity = 0; // what the kernels are told: BigListCapacity, or OPENMVS_OPENCL_TEST_REFINE_BIGLIST
	Buffer statsBlockSums; // 2 floats per window-statistics block of every pair-direction of one evaluation
	Buffer terms; // the raw per-vertex terms of one evaluation (TermsLayout), downloaded at once into termsHost
	std::vector<float> termsHost;
	Buffer vertexVerticesCont, vertexVerticesSizes, vertexVerticesPointers, vertBoundary;
	Buffer vertexFacesCont, vertexFacesSizes, vertexFacesPointers;
	// ListFaceAreas() scratch: two per-view face histograms and the reduced per-face areas; between the preparations
	// the histograms hold the spatial face order (bFacesOrdered)
	Buffer faceHist[2], faceAreas;
	Buffer ownerBits; // per view, one bit per face set iff the face won at least one pixel (OwnerWords() words per view)
	// the owner list of the reference view of the running group (see CountOwners in SceneRefineCL.cl): the counts
	// of its runs of owner words, their offsets (ownerParts+1, the last the length), the compacted list, the list
	// sorted by tile (each as long as the faces, the most a view may own), the tile counts and positions of the
	// sort's parts (SortChunks x MaxTileBuckets); and the views' cameras at the current scale, and the tile grid of the sort
	Buffer ownerCounts, ownerOffsets, ownerList, ownerListSorted, ownerTiles, cameras;
	cl_uint ownerParts = 0;
	int tileShiftX = 6, tileShiftY = 3;
	// the pools (see the class note): the size of their slots (the largest view at the finest scale), the face-map
	// slots and which views they hold, per view whether its owner bits are set for the current vertices, the
	// rasterizations of the running evaluation (for the log); the image slots and which views they hold, the
	// uploads of the running evaluation (for the log)
	Image8U::Size slotSize = Image8U::Size(0,0);
	std::vector<Buffer> faceMaps;
	SlotPool faceMapPool;
	std::vector<uint8_t> viewOwnerBits;
	size_t numRasterized = 0;
	std::vector<ImageSlot> imageSlots;
	SlotPool imagePool;
	size_t numUploaded = 0;
	// the per-face slots of the accumulation (3 floats per face, then 1 and 1), the per-vertex direction word of
	// the current group and direction count
	Buffer faceAcc, facePixels, faceFoot, dirWord, vertexCount;

	// the views' images at two scales on the host: this scale's (hostViews[hostCur]), uploaded into the image slots
	// when needed, and the next one's, prepared by PrefetchImages()' thread while this scale runs
	HostViewsArr hostViews[2];
	unsigned hostCur = 0;
	// the image area of the current scale and of each next one relative to it (InitImages)
	std::vector<float> scaleAreas;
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
	for (View& view: views)
		view.keepMask.Release();
	for (Buffer& faceMap: faceMaps)
		faceMap.Release();
	for (ImageSlot& slot: imageSlots)
		slot.Release();
	for (Buffer* b: {&vertices, &vertexOutcodes, &faces, &faceNormals, &projDepth, &mask, &dirBits, &imageAB, &gradSum, &depthA, &raysA, &faceList, &faceListCount, &bigList, &bigCount, &statsBlockSums, &terms,
			&vertexVerticesCont, &vertexVerticesSizes, &vertexVerticesPointers, &vertBoundary,
			&vertexFacesCont, &vertexFacesSizes, &vertexFacesPointers, &faceHist[0], &faceHist[1], &faceAreas, &ownerBits,
			&ownerCounts, &ownerOffsets, &ownerList, &ownerListSorted, &ownerTiles, &cameras, &faceAcc, &facePixels, &faceFoot, &dirWord, &vertexCount})
		b->Release();
	for (cl_kernel k: {kVertexOutcodes, kListFaceCandidates, kProjectMeshDepth, kProjectMeshFace, kProjectMeshOwners, kComputeFaceNormal, kComputeSmoothnessGradient, kFaceHistogram, kReduceFaceAreasPair,
			kCountOwners, kScanViewCounts, kCompactOwners, kCountOwnerTiles, kScanOwnerTiles, kScatterOwnerTiles, kFaceDepth, kPixelRays, kImageMeshWarp, kComputeWindowStats, kAccumulateFacePhoto,
			kReduceBlockSums, kGatherVertexPhoto, kProjectMeshDepthBig, kProjectMeshFaceBig, kProjectMeshOwnersBig, kAccumulateFacePhotoBig})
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
	// the constants of SceneRefineCommon.h, the floats as exact hexadecimal literals
	program = dev->BuildProgram(String::FormatString("-cl-std=CL1.2 -DBORDER=%d -DHALF_SIZE=%d -DMIN_WINDOW_COUNT=%d -DVAR_FLOOR=%af -DRELIABILITY_VAR_OFFSET=%af",
		Refine::Border, Refine::HalfSize, Refine::MinWindowCount, (double)Refine::VarFloor, (double)Refine::ReliabilityVarOffset), kSceneRefineCL, "mesh refinement");
	if (program == NULL)
		return false;
	kVertexOutcodes = Kernel("VertexOutcodes");
	kListFaceCandidates = Kernel("ListFaceCandidates");
	kProjectMeshDepth = Kernel("ProjectMeshDepth");
	kProjectMeshFace = Kernel("ProjectMeshFace");
	kProjectMeshOwners = Kernel("ProjectMeshOwners");
	kProjectMeshDepthBig = Kernel("ProjectMeshDepthBig");
	kProjectMeshFaceBig = Kernel("ProjectMeshFaceBig");
	kProjectMeshOwnersBig = Kernel("ProjectMeshOwnersBig");
	kComputeFaceNormal = Kernel("ComputeFaceNormal");
	kComputeSmoothnessGradient = Kernel("ComputeSmoothnessGradient");
	kFaceHistogram = Kernel("FaceHistogram");
	kReduceFaceAreasPair = Kernel("ReduceFaceAreasPair");
	kCountOwners = Kernel("CountOwners");
	kScanViewCounts = Kernel("ScanViewCounts");
	kCompactOwners = Kernel("CompactOwners");
	kCountOwnerTiles = Kernel("CountOwnerTiles");
	kScanOwnerTiles = Kernel("ScanOwnerTiles");
	kScatterOwnerTiles = Kernel("ScatterOwnerTiles");
	kFaceDepth = Kernel("FaceDepth");
	kPixelRays = Kernel("PixelRays");
	kImageMeshWarp = Kernel("ImageMeshWarp");
	kComputeWindowStats = Kernel("ComputeWindowStats");
	kAccumulateFacePhoto = Kernel("AccumulateFacePhoto");
	kAccumulateFacePhotoBig = Kernel("AccumulateFacePhotoBig");
	kReduceBlockSums = Kernel("ReduceBlockSums");
	kGatherVertexPhoto = Kernel("GatherVertexPhoto");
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

cl_mem MeshRefineCL::CreateSlotImage(const char* what)
{
	ASSERT(slotSize.area() > 0);
	if ((size_t)slotSize.width > dev->maxImageWidth || (size_t)slotSize.height > dev->maxImageHeight) {
		VERBOSE("error: the OpenCL mesh refinement needs %s of %dx%d pixels, the device allows %ux%u",
			what, slotSize.width, slotSize.height, (unsigned)dev->maxImageWidth, (unsigned)dev->maxImageHeight);
		bFailed = true;
		return NULL;
	}
	if (!Account(sizeof(float)*slotSize.area(), what))
		return NULL;
	const cl_image_format format = {CL_R, CL_FLOAT};
	cl_image_desc desc;
	memset(&desc, 0, sizeof(desc));
	desc.image_type = CL_MEM_OBJECT_IMAGE2D;
	desc.image_width = (size_t)slotSize.width;
	desc.image_height = (size_t)slotSize.height;
	cl_int err;
	cl_mem m = clCreateImage(dev->context, CL_MEM_READ_ONLY, &format, &desc, NULL, &err);
	CL_CHECK(err);
	// zeros, so that no texel of the slot is ever undefined (a smaller view leaves the rest of the slot to the
	// views before it)
	const cl_float4 zero = {{0.f, 0.f, 0.f, 0.f}};
	const size_t origin[3] = {0, 0, 0}, region[3] = {(size_t)slotSize.width, (size_t)slotSize.height, 1};
	CL_CHECK(clEnqueueFillImage(queue, m, &zero, origin, region, 0, NULL, NULL));
	return m;
}

// the arguments in order
template <typename... Args>
void MeshRefineCL::SetArgs(cl_kernel kernel, const Args&... args)
{
	cl_uint idx(0);
	const cl_int errs[] = {clSetKernelArg(kernel, idx++, sizeof(Args), &args)...};
	for (const cl_int err: errs)
		CL_CHECK(err);
}
template <typename... Args>
void MeshRefineCL::Launch(cl_kernel kernel, size_t numItems, const Args&... args)
{
	ASSERT(numItems > 0);
	SetArgs(kernel, args...);
	const size_t local(64), global((numItems + local - 1) / local * local); // 64 = RASTER_GROUP of SceneRefineCL.cl
	CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &global, &local, 0, NULL, NULL));
}
template <typename... Args>
void MeshRefineCL::LaunchGroups(cl_kernel kernel, size_t numGroups, const Args&... args)
{
	ASSERT(numGroups > 0);
	SetArgs(kernel, args...);
	const size_t local(OwnerGroupSize), global(numGroups * OwnerGroupSize);
	CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &global, &local, 0, NULL, NULL));
}
template <typename... Args>
void MeshRefineCL::LaunchPixels(cl_kernel kernel, int width, int height, const Args&... args)
{
	ASSERT(width > 0 && height > 0);
	SetArgs(kernel, args...);
	const size_t local[2] = {16, 4}, global[2] = {((size_t)width + 15) / 16 * 16, ((size_t)height + 3) / 4 * 4};
	CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 2, NULL, global, local, 0, NULL, NULL));
}
template <typename... Args>
void MeshRefineCL::LaunchTiles(cl_kernel kernel, int width, int height, const Args&... args)
{
	ASSERT(width > 0 && height > 0);
	SetArgs(kernel, args...);
	const size_t local[2] = {16, 16}, global[2] = {((size_t)width + 15) / 16 * 16, ((size_t)height + 15) / 16 * 16};
	CL_CHECK(clEnqueueNDRangeKernel(queue, kernel, 2, NULL, global, local, 0, NULL, NULL));
}

void MeshRefineCL::TestSlots(uint32_t& numFaceMaps, uint32_t& numImages)
{
	numFaceMaps = numImages = 0;
	if (const char* const testSlots = getenv("OPENMVS_OPENCL_TEST_REFINE_SLOTS")) {
		char* end(NULL);
		numFaceMaps = numImages = (uint32_t)std::strtoul(testSlots, &end, 10);
		if (end && *end == ',')
			numImages = (uint32_t)std::strtoul(end+1, NULL, 10);
		if (numFaceMaps > 0)
			numFaceMaps = MAXF(numFaceMaps, 2u);
		if (numImages > 0)
			numImages = MAXF(numImages, 2u);
	}
}
uint32_t MeshRefineCL::TestBigListCapacity()
{
	if (const char* const test = getenv("OPENMVS_OPENCL_TEST_REFINE_BIGLIST"))
		return (uint32_t)MINF(std::strtoul(test, NULL, 10), (unsigned long)BigListCapacity);
	return (uint32_t)BigListCapacity;
}
uint32_t MeshRefineCL::NumValidViews() const
{
	uint32_t numValid(0);
	for (const Image& imageData: images)
		if (imageData.IsValid())
			++numValid;
	return numValid;
}

size_t MeshRefineCL::DeviceMemoryEstimate(uint32_t maxFaceArea, float fDecimate, float scale, const std::vector<float>& areas)
{
	EstimatePreparedMesh(maxFaceArea, fDecimate, scale);
	double bytes(0), maxArea(0);
	for (const Image& imageData: images) {
		if (!imageData.IsValid())
			continue;
		// the size PrepareRefineImage loads the image at
		unsigned level(nResolutionLevel);
		const unsigned imageSize(imageData.RecomputeMaxResolution(level, nMinResolution));
		const double s((double)imageSize / MAXF(imageData.width, imageData.height));
		const double area((double)imageData.width*s * (double)imageData.height*s);
		if (MayHaveKeepMask(imageData))
			bytes += area * sizeof(uint8_t); // keep-mask at the finest scale
		maxArea = MAXF(maxArea, area);
	}
	// two slots of each pool, each for the largest view at the finest scale
	bytes += 2 * maxArea * (sizeof(FIndex) + sizeof(float)*NumImagePlanes());
	// the scratch of the largest view (depth bits 4, mask 1, direction bits 4, imageAB 4, sums 4, depth 4, face list 4 bytes;
	// the reference rays, one float per column and row, are negligible), and the big-face list
	bytes += maxArea * 25;
	bytes += (BigListCapacity + 1) * sizeof(uint32_t);
	bytes += (maxArea / (16*16) + 1) * 2*sizeof(float) * NumDirections();
	// the meshes: the input during the preparation of the first scale, then the prepared ones
	bytes += (double)FirstMeshBytes(areas);
	return (size_t)bytes;
}

void MeshRefineCL::EstimatePreparedMesh(uint32_t maxArea, float fDecimate, float scale)
{
	TD_TIMER_STARTD();
	const Mesh& mesh = scene.mesh;
	const size_t numFaces(mesh.faces.size()), numVertices(mesh.vertices.size());
	// the measured prepared faces per target area (EstimatePreparedMesh), with a margin of 5%: an estimate below the
	// prepared mesh lets the first face-map slots take room GrowPools keeps for the meshes after the preparation
	constexpr double FacesPerTargetArea(1.28);
	// the projected area of the input mesh at the first scale (px2)
	double area(0);
	if (numFaces > 0) {
		Unsigned8Arr usedImages;
		ListPairImages(pairs, images.size(), usedImages);
		std::vector<double> scale2(images.size(), 0.); // image size at the first scale to the camera's, squared
		FOREACH(idxImage, images) {
			const Image& imageData = images[idxImage];
			if (!imageData.IsValid() || !usedImages[idxImage])
				continue;
			unsigned level(nResolutionLevel);
			const unsigned imageSize(imageData.RecomputeMaxResolution(level, nMinResolution));
			scale2[idxImage] = SQUARE((double)imageSize / MAXF(imageData.width, imageData.height) * scale);
		}
		const size_t stride(MAXF(numFaces/100000, (size_t)1));
		std::vector<float> viewAreas(images.size());
		size_t numSamples(0);
		for (size_t f=0; f<numFaces; f+=stride, ++numSamples) {
			const Mesh::Face& face = mesh.faces[f];
			FOREACH(idxImage, images) {
				float& viewArea = viewAreas[idxImage];
				viewArea = -1.f;
				if (scale2[idxImage] == 0)
					continue;
				const Image& imageData = images[idxImage];
				Point2f pt[3];
				int k(0);
				for (; k<3; ++k) {
					const Point3 X(imageData.camera.TransformPointW2C(Cast<REAL>(mesh.vertices[face[k]])));
					if (X.z <= 0)
						break;
					pt[k] = Cast<float>(imageData.camera.TransformPointC2I(X));
				}
				if (k < 3)
					continue;
				const Point2f c((pt[0]+pt[1]+pt[2])/3.f);
				if (c.x < 0 || c.y < 0 || c.x >= (float)imageData.width || c.y >= (float)imageData.height)
					continue;
				viewArea = (float)(ABS((pt[1]-pt[0]).cross(pt[2]-pt[0]))*0.5f * scale2[idxImage]);
			}
			float pairArea(0);
			for (const PairIdx& pair: pairs) {
				const float a(viewAreas[pair.i]), b(viewAreas[pair.j]);
				if (a >= 0 && b >= 0)
					pairArea = MAXF(pairArea, MINF(a, b));
			}
			area += pairArea;
		}
		area *= (double)numFaces / numSamples;
	}
	// PrepareRefineMesh at the first scale: the decimation (auto: towards maxArea/2, or 64/2 without a maximum; else
	// by fDecimate) and, with a maximum area, one subdivision (each face into at most four)
	const double targetArea((maxArea > 0 ? maxArea : 64) * 0.5);
	const double decimated(fDecimate <= 0.f ? (double)numFaces : (double)numFaces * MINF(fDecimate, 1.f));
	double faces(FacesPerTargetArea * area / targetArea);
	if (fDecimate > 0.f)
		faces = MAXF(faces, decimated);
	faces = MINF(faces, maxArea > 0 ? 4*decimated : decimated);
	preparedFaces = (size_t)faces;
	preparedVertices = numFaces > 0 ? (size_t)(faces * numVertices / numFaces) : 0;
	DEBUG_EXTRA("OpenCL mesh refinement: the input mesh projects to %.0f px2 at the first scale, the prepared mesh estimated at %zu faces and %zu vertices (%s)",
		area, preparedFaces, preparedVertices, TD_TIMER_GET_FMT().c_str());
}

size_t MeshRefineCL::FirstMeshBytes(const std::vector<float>& ratios) const
{
	const size_t numFaces(scene.mesh.faces.size()), numVertices(scene.mesh.vertices.size());
	std::vector<std::pair<size_t,size_t>> buffers(MeshBuffers(preparedFaces, preparedVertices, 6*preparedVertices, 3*preparedFaces));
	const std::vector<std::pair<size_t,size_t>> input(MeshBuffers(numFaces, numVertices, 6*numVertices, 3*numFaces, false));
	size_t bytes(0);
	for (const size_t b: {0, 1, 2, 4, 5, 6}) { // vertices, outcodes, faces, the histograms and the areas (MeshBuffers)
		buffers[b].first = input[b].second;
		bytes += input[b].second;
	}
	return bytes + MeshGrowth(buffers, ratios);
}

// the host half of a scale's images (MeshRefineCUDA::PrepareImages), into hosts
bool MeshRefineCL::PrepareImages(float scale, float sigma, HostViewsArr& hosts)
{
	hosts.Resize(images.GetSize());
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
		HostView& host = hosts[idxImage];
		host.image.release();
		host.imageGrad[0].release();
		host.imageGrad[1].release();
		host.keepMask.release();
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
	refine.prefetchResult = refine.PrepareImages(refine.prefetchScale, refine.prefetchSigma, refine.hostViews[refine.hostCur^1]);
	return NULL;
}

bool MeshRefineCL::InitImages(float scale, float sigma, const std::vector<float>& areas)
{
	ASSERT(!areas.empty() && areas.front() == 1.f);
	scaleAreas = areas;
	bool bPrepared(false);
	if (prefetchPending) {
		prefetchThread.join();
		prefetchPending = false;
		bPrepared = (prefetchScale == scale && prefetchSigma == sigma && prefetchResult);
	}
	if (!bPrepared && !PrepareImages(scale, sigma, hostViews[hostCur^1]))
		return false;
	// the previous scale's images are no longer read (the last evaluation waited for its terms), and the next
	// prefetch will prepare its images into them: free them now
	CL_CHECK(clFinish(queue));
	for (HostView& host: hostViews[hostCur]) {
		host.image.release();
		host.imageGrad[0].release();
		host.imageGrad[1].release();
		host.keepMask.release();
	}
	hostCur ^= 1;
	return UploadImages();
}

Image8U::Size MeshRefineCL::FinestSize(const Image& imageData) const
{
	ASSERT(imageData.IsValid());
	unsigned level(nResolutionLevel);
	const unsigned imageSize(imageData.RecomputeMaxResolution(level, nMinResolution));
	// the image file's size resized like ReloadImage() in PrepareRefineImage, without loading the pixels
	Image imageCopy(imageData);
	imageCopy.image.release();
	if (!imageCopy.ReloadImage(scene.platforms, imageSize, false))
		return Image8U::Size(0,0); // PrepareRefineImage has loaded it, so only a file changed meanwhile: UploadImages
		                           // sizes for this scale's view then, and fails a later scale whose view is larger
	return Image8U::Size((int)imageCopy.width, (int)imageCopy.height);
}

bool MeshRefineCL::MayHaveKeepMask(const Image& imageData)
{
	return imageData.IsUndistortedOnRead() ||
		(OPTREFINE::nIgnoreMaskLabel >= 0 && (!imageData.mask.empty() || File::isFile(imageData.GetMaskFileName())));
}

// the device half: the views of the new scale (their images stay on the host until a pass needs them), the
// keep-masks, the first two slots of each pool, the per-pixel scratch of the largest view, and the working size
// and camera PrepareImages() derived applied to the scene's Image. The keep-masks, the slots and the scratch are
// sized at the first scale for the finest one (FinestSize, before the scene's Image takes the working size), so
// they never grow, and the pools are sized beside them
bool MeshRefineCL::UploadImages()
{
	const HostViewsArr& hosts = hostViews[hostCur];
	ASSERT(hosts.GetSize() == images.GetSize());
	if (views.GetSize() != images.GetSize()) {
		views.Resize(images.GetSize());
		FOREACH(idxImage, views)
			views[idxImage].finestSize = (images[idxImage].IsValid() ? FinestSize(images[idxImage]) : Image8U::Size(0,0));
	}
	Image8U::Size maxSize(0,0), maxScaleSize(0,0); // the largest view of the finest scale and of this one
	FOREACH(idxImage, views) {
		View& view = views[idxImage];
		const HostView& host = hosts[idxImage];
		view.size = Image8U::Size(0,0);
		if (host.image.empty())
			continue;
		Image& imageData = images[idxImage];
		imageData.ReleaseImage();
		imageData.width = host.width;
		imageData.height = host.height;
		imageData.camera = host.camera;
		Image8U::Size& size(view.size);
		size = host.image.size();
		ASSERT(host.image.isContinuous());
		if (NumImagePlanes() > 1)
			for (int i=0; i<2; ++i)
				ASSERT(host.imageGrad[i].size() == size && host.imageGrad[i].isContinuous());
		ASSERT(view.finestSize.area() == 0 || (size.width <= view.finestSize.width && size.height <= view.finestSize.height));
		view.keepMaskValid = !host.keepMask.empty();
		if (view.keepMaskValid) {
			Image8U keepBytes;
			host.keepMask.copyTo(keepBytes);
			ASSERT(keepBytes.isContinuous());
			if (!Ensure(view.keepMask, MAXF((size_t)view.finestSize.area(), keepBytes.total()), "a keep-mask") ||
				!Upload(view.keepMask, keepBytes.ptr(), keepBytes.total(), "a keep-mask"))
				return false;
		}
		maxSize.width = MAXF(maxSize.width, MAXF(size.width, view.finestSize.width));
		maxSize.height = MAXF(maxSize.height, MAXF(size.height, view.finestSize.height));
		maxScaleSize.width = MAXF(maxScaleSize.width, size.width);
		maxScaleSize.height = MAXF(maxScaleSize.height, size.height);
	}
	if (slotSize.area() == 0) {
		slotSize = maxSize;
	} else if (maxSize.width > slotSize.width || maxSize.height > slotSize.height) {
		// only if an image file changed size since the first scale (FinestSize)
		VERBOSE("error: the OpenCL mesh refinement sized its slots for %dx%d pixels, a view of this scale has %dx%d", slotSize.width, slotSize.height, maxSize.width, maxSize.height);
		bFailed = true;
		return false;
	}
	const size_t area(slotSize.area());
	if (!Ensure(projDepth, sizeof(uint32_t)*area, "the depth bits") ||
		!Ensure(mask, sizeof(uint8_t)*area, "the warp mask") ||
		!Ensure(dirBits, sizeof(uint32_t)*area, "the direction bits") ||
		!Ensure(imageAB, sizeof(float)*area, "the warped image") ||
		!Ensure(gradSum, sizeof(float)*area, "the photometric sums") ||
		!Ensure(depthA, sizeof(float)*area, "the reference depth map") ||
		!Ensure(raysA, sizeof(float)*(slotSize.width + slotSize.height), "the reference rays") ||
		!Ensure(faceList, sizeof(uint32_t)*area, "the face list") ||
		!Ensure(faceListCount, sizeof(uint32_t), "the face list") ||
		!Ensure(bigList, sizeof(uint32_t)*BigListCapacity, "the big-face list") ||
		!Ensure(bigCount, sizeof(uint32_t), "the big-face list"))
		return false;
	bigCapacity = TestBigListCapacity();
	// one slot per 16x16 block of the window-statistics grid per pair-direction (an upper bound, see CUDA)
	const size_t maxBlocks(((size_t)slotSize.width + 15)/16 * (((size_t)slotSize.height + 15)/16));
	if (!Ensure(statsBlockSums, sizeof(float)*2*maxBlocks*NumDirections(), "the window statistics"))
		return false;
	// the slots: at the first scale, before the first preparation (which needs only face maps), two image slots and
	// as many face-map slots as PoolSlots gives beside the meshes (FirstMeshBytes: the preparation's buffers at the
	// input's size, the estimated prepared mesh and what the next scales' meshes may add, as GrowPools will keep
	// after the preparation); GrowPools adds slots once each scale's mesh is known. If the meshes do not fit beside
	// two slots of each pool, fail now rather than after the preparation
	if (faceMaps.empty()) {
		const size_t reserve(FirstMeshBytes(scaleAreas));
		const uint32_t numFirst(MINF(2u, NumValidViews()));
		if (allocated + reserve + numFirst*(FaceMapSlotBytes() + ImageSlotBytes()) > budget) {
			VERBOSE("error: the OpenCL mesh refinement does not fit the device memory: the meshes need an estimated %.2f GB beside two slots of each pool, %.2f of %.2f GB are allocated",
				(double)reserve/(1024*1024*1024), (double)allocated/(1024*1024*1024), (double)budget/(1024*1024*1024));
			bFailed = true;
			return false;
		}
		uint32_t numFaceMaps, numImages, testFaceMaps, testImages;
		PoolSlots(reserve + 2*ImageSlotBytes(), numFaceMaps, numImages);
		TestSlots(testFaceMaps, testImages);
		if (testFaceMaps > 0)
			numFaceMaps = MINF(numFaceMaps, testFaceMaps);
		faceMaps.resize(MAXF(numFaceMaps, numFirst));
		for (Buffer& faceMap: faceMaps)
			if (!Ensure(faceMap, FaceMapSlotBytes(), "a face map"))
				return false;
		faceMapPool.Grow((uint32_t)faceMaps.size());
		for (uint32_t i=0; i<numFirst; ++i)
			if (!AddImageSlot())
				return false;
		VERBOSE("OpenCL mesh refinement: %u face-map and %u image slots for %u views before the preparation%s, %.2f of %.2f GB allocated, %.2f GB kept for the meshes",
			(unsigned)faceMaps.size(), (unsigned)imageSlots.size(), NumValidViews(), testFaceMaps > 0 ? " (OPENMVS_OPENCL_TEST_REFINE_SLOTS)" : "",
			(double)allocated/(1024*1024*1024), (double)budget/(1024*1024*1024), (double)reserve/(1024*1024*1024));
	}
	imagePool.Clear(views.size());
	ReleaseFaceMaps();
	// the views' cameras at this scale (zeros for an invalid view, whose owner list is empty) and the tile grid
	// of the owner sort: 64x8 pixel tiles, coarsened until the largest view of this scale has at most MaxTileBuckets
	{
		std::vector<ClCamera> clCameras(images.GetSize());
		memset(clCameras.data(), 0, sizeof(ClCamera)*clCameras.size());
		FOREACH(idxImage, images)
			if (images[idxImage].IsValid() && views[idxImage].size.area() > 0)
				clCameras[idxImage] = MakeCLCamera(images[idxImage].camera, views[idxImage].size);
		if (!Upload(cameras, clCameras.data(), sizeof(ClCamera)*clCameras.size(), "the cameras"))
			return false;
	}
	tileShiftX = 6; tileShiftY = 3;
	const auto tileBuckets = [&]() {
		return (((uint32_t)maxScaleSize.width + (1u<<tileShiftX) - 1) >> tileShiftX) * (((uint32_t)maxScaleSize.height + (1u<<tileShiftY) - 1) >> tileShiftY);
	};
	for (bool bX=true; tileBuckets() > MaxTileBuckets; bX=!bX)
		++(bX ? tileShiftX : tileShiftY);
	iteration = 0;
	nScale = 0;
	return true;
}

std::vector<std::pair<size_t,size_t>> MeshRefineCL::MeshBuffers(size_t numFaces, size_t numVertices, size_t numAdjacent, size_t numIncident, bool bOrdered) const
{
	const TermsLayout layout(numVertices);
	std::vector<std::pair<size_t,size_t>> buffers;
	const auto add = [&](const Buffer& buffer, size_t need) { buffers.emplace_back(buffer.size, need); };
	add(vertices, sizeof(Vertex)*numVertices); add(vertexOutcodes, numVertices);
	add(faces, sizeof(Face)*numFaces); add(faceNormals, sizeof(Point3f)*numFaces);
	add(faceHist[0], (bOrdered ? sizeof(Face) : sizeof(uint32_t))*numFaces); add(faceHist[1], sizeof(uint32_t)*numFaces); add(faceAreas, sizeof(uint16_t)*numFaces);
	add(terms, sizeof(float)*layout.size); add(dirWord, sizeof(uint32_t)*numVertices); add(vertexCount, sizeof(uint32_t)*numVertices);
	add(faceAcc, sizeof(float)*3*numFaces); add(facePixels, sizeof(float)*numFaces); add(faceFoot, sizeof(float)*numFaces);
	add(ownerBits, sizeof(uint32_t)*((numFaces + 31) / 32)*images.size()); add(ownerList, sizeof(uint32_t)*numFaces); add(ownerListSorted, sizeof(uint32_t)*numFaces);
	add(vertexVerticesCont, sizeof(uint32_t)*numAdjacent); add(vertexVerticesSizes, sizeof(uint32_t)*numVertices);
	add(vertexVerticesPointers, sizeof(uint32_t)*numVertices); add(vertBoundary, numVertices);
	add(vertexFacesCont, sizeof(uint32_t)*numIncident); add(vertexFacesSizes, sizeof(uint32_t)*numVertices); add(vertexFacesPointers, sizeof(uint32_t)*numVertices);
	return buffers;
}
size_t MeshRefineCL::MeshGrowth(std::vector<std::pair<size_t,size_t>> buffers, const std::vector<float>& ratios)
{
	size_t bytes(0);
	for (const float ratio: ratios) {
		for (std::pair<size_t,size_t>& buffer: buffers) {
			const size_t need((size_t)((double)buffer.second*ratio));
			if (need > buffer.first) {
				bytes += need;
				buffer.first = need;
			}
		}
	}
	return bytes;
}
void MeshRefineCL::PoolSlots(size_t reserve, uint32_t& numFaceMaps, uint32_t& numImages) const
{
	const uint32_t numViews(NumValidViews());
	const size_t faceMapBytes(FaceMapSlotBytes()), imageBytes(ImageSlotBytes());
	const size_t freeBytes(budget > allocated + reserve ? budget - allocated - reserve : 0);
	const size_t poolBytes(freeBytes + faceMaps.size()*faceMapBytes + imageSlots.size()*imageBytes);
	numImages = (uint32_t)MINF(poolBytes / (2*faceMapBytes + imageBytes), (size_t)numViews);
	numFaceMaps = (uint32_t)MINF((poolBytes - MINF(poolBytes, numImages*imageBytes)) / faceMapBytes, (size_t)numViews);
	if (numFaceMaps == numViews)
		numImages = (uint32_t)MINF((poolBytes - numFaceMaps*faceMapBytes) / imageBytes, (size_t)numViews);
}

bool MeshRefineCL::AddImageSlot()
{
	imageSlots.emplace_back();
	ImageSlot& slot = imageSlots.back();
	if ((slot.image = CreateSlotImage("an image")) == NULL)
		return false;
	if (NumImagePlanes() > 1)
		for (cl_mem& grad: slot.imageGrad)
			if ((grad = CreateSlotImage("an image gradient")) == NULL)
				return false;
	imagePool.Grow((uint32_t)imageSlots.size());
	return true;
}

bool MeshRefineCL::GrowPools()
{
	if (bFailed)
		return false;
	ASSERT(!scaleAreas.empty() && scaleAreas.front() == 1.f);
	size_t numAdjacent(0), numIncident(0);
	for (const Mesh::VertexIdxArr& verts: scene.mesh.vertexVertices)
		numAdjacent += verts.size();
	for (const Mesh::FaceIdxArr& vfaces: scene.mesh.vertexFaces)
		numIncident += vfaces.size();
	// this scale's mesh first (ratio 1: its buffers allocated only later, like the face normals in ScoreMesh, are not
	// there yet), then the next scales'; without it the last scale's pools took what its own mesh still needed
	const size_t reserve(MeshGrowth(MeshBuffers(scene.mesh.faces.size(), scene.mesh.vertices.size(), numAdjacent, numIncident), scaleAreas));
	uint32_t numFaceMaps, numImages;
	PoolSlots(reserve, numFaceMaps, numImages);
	uint32_t testFaceMaps, testImages;
	TestSlots(testFaceMaps, testImages);
	if (testFaceMaps > 0)
		numFaceMaps = MINF(numFaceMaps, testFaceMaps);
	if (testImages > 0)
		numImages = MINF(numImages, testImages);
	// the meshes must fit beside the slots there are, which never shrink: else fail now, before this scale's
	// evaluations, rather than at an allocation of a later scale
	if (allocated + reserve > budget) {
		VERBOSE("error: the OpenCL mesh refinement does not fit the device memory: the meshes of this and the next scales need %.2f GB, %.2f of %.2f GB are allocated",
			(double)reserve/(1024*1024*1024), (double)allocated/(1024*1024*1024), (double)budget/(1024*1024*1024));
		bFailed = true;
		return false;
	}
	// the slots only grow, each pool towards its share, and only into what the budget leaves beside the reserve:
	// PoolSlots shares the slots there are anew, so a pool may already hold more than its share, and the other one
	// must not take the whole share then (images first, then face maps)
	size_t freeBytes(budget - allocated - reserve);
	const uint32_t addImages(MINF(numImages > (uint32_t)imageSlots.size() ? numImages - (uint32_t)imageSlots.size() : 0u, (uint32_t)(freeBytes / ImageSlotBytes())));
	freeBytes -= addImages * ImageSlotBytes();
	const uint32_t addFaceMaps(MINF(numFaceMaps > (uint32_t)faceMaps.size() ? numFaceMaps - (uint32_t)faceMaps.size() : 0u, (uint32_t)(freeBytes / FaceMapSlotBytes())));
	numFaceMaps = (uint32_t)faceMaps.size() + addFaceMaps;
	numImages = (uint32_t)imageSlots.size() + addImages;
	faceMaps.resize(numFaceMaps);
	for (Buffer& faceMap: faceMaps)
		if (!Ensure(faceMap, FaceMapSlotBytes(), "a face map"))
			return false;
	faceMapPool.Grow(numFaceMaps);
	while ((uint32_t)imageSlots.size() < numImages)
		if (!AddImageSlot())
			return false;
	VERBOSE("OpenCL mesh refinement: %u face-map and %u image slots for %u views%s, %.2f of %.2f GB allocated, %.2f GB kept for the meshes of this and the next scales",
		numFaceMaps, numImages, NumValidViews(), testFaceMaps > 0 || testImages > 0 ? " (OPENMVS_OPENCL_TEST_REFINE_SLOTS)" : "",
		(double)allocated/(1024*1024*1024), (double)budget/(1024*1024*1024), (double)reserve/(1024*1024*1024));
	return true;
}

// every face id once, ordered along a Morton curve through the face centroids (10 bits per axis over the bounding
// cube of the vertices, ties in id order): the rasterizer's passes read the three vertices of each face, and the
// meshes come out of the preparation with their vertex ids scattered over the whole buffer (a wave of 64 faces in
// id order touches ~140-210 distinct cache lines of the vertices, ~50-60 in this order). Only the order in which
// the faces are listed changes, never an id, and every pass writes with atomic min/or, so the face maps and owner
// bits are the same as in id order. Least significant digit radix sort in two passes of 15 bits.
static void SpatialFaceOrder(const Mesh& mesh, std::vector<uint32_t>& order)
{
	const size_t numFaces(mesh.faces.size());
	order.resize(numFaces);
	if (numFaces == 0)
		return;
	Point3f ptMin(mesh.vertices.front()), ptMax(ptMin);
	for (const Mesh::Vertex& X: mesh.vertices) {
		ptMin.x = MINF(ptMin.x, X.x); ptMin.y = MINF(ptMin.y, X.y); ptMin.z = MINF(ptMin.z, X.z);
		ptMax.x = MAXF(ptMax.x, X.x); ptMax.y = MAXF(ptMax.y, X.y); ptMax.z = MAXF(ptMax.z, X.z);
	}
	const float extent(MAXF(ptMax.x - ptMin.x, MAXF(ptMax.y - ptMin.y, ptMax.z - ptMin.z)));
	const float toCell(extent > 0 && std::isfinite(extent) ? 1023.f / extent : 0.f);
	const auto quantize = [&](float v, float v0) -> uint32_t {
		const float q((v - v0) * toCell);
		return q >= 0.f && q <= 1023.f ? (uint32_t)q : 0u; // a non-finite coordinate goes to cell 0
	};
	const auto spread = [](uint32_t x) -> uint32_t { // the 10 bits of x to every third bit
		x = (x | (x << 16)) & 0x030000FFu;
		x = (x | (x << 8)) & 0x0300F00Fu;
		x = (x | (x << 4)) & 0x030C30C3u;
		x = (x | (x << 2)) & 0x09249249u;
		return x;
	};
	std::vector<uint64_t> keys(numFaces), tmp(numFaces);
	#ifdef MESHCLOPT_USE_OPENMP
	#pragma omp parallel for
	for (int64_t i = 0; i < (int64_t)numFaces; ++i) {
		const size_t f((size_t)i);
	#else
	for (size_t f = 0; f < numFaces; ++f) {
	#endif
		const Mesh::Face& face = mesh.faces[f];
		const Point3f c((mesh.vertices[face[0]] + mesh.vertices[face[1]] + mesh.vertices[face[2]]) * (1.f/3.f));
		const uint32_t code(spread(quantize(c.x, ptMin.x)) | (spread(quantize(c.y, ptMin.y)) << 1) | (spread(quantize(c.z, ptMin.z)) << 2));
		keys[f] = PairIdx(code, (uint32_t)f).idx; // code in the high half, so the sort key is (code, id)
	}
	constexpr unsigned digitBits(15);
	constexpr size_t numDigits(size_t(1) << digitBits);
	std::vector<size_t> offsets(numDigits);
	for (unsigned shift = 32; shift < 62; shift += digitBits) {
		std::fill(offsets.begin(), offsets.end(), size_t(0));
		for (const uint64_t k: keys)
			++offsets[(k >> shift) & (numDigits - 1)];
		size_t sum(0);
		for (size_t& o: offsets) {
			const size_t n(o);
			o = sum;
			sum += n;
		}
		for (const uint64_t k: keys)
			tmp[offsets[(k >> shift) & (numDigits - 1)]++] = k;
		keys.swap(tmp);
	}
	for (size_t i = 0; i < numFaces; ++i)
		order[i] = (uint32_t)keys[i];
}

// extract array of triangles incident to each vertex (MeshRefineCUDA::ListVertexFacesPre)
void MeshRefineCL::ListVertexFacesPre()
{
	scene.mesh.EmptyExtra();
	scene.mesh.ListIncidentFaces();
	bFacesOrdered = false; // the faces in id order until ListVertexFacesPost()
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
	// the evaluation buffers, sized here since this mesh is final for the scale: the terms and their host
	// mirror, the per-face accumulators (20 bytes per face), the per-vertex direction words and counts, the
	// per-view owner bits (every word of a valid view is rewritten by each rasterization with owner bits, an
	// invalid view's words stay clear), and the owner list of one view: count, offsets, the list and its sorted
	// copy (as long as the faces, the most a view may own)
	const TermsLayout layout(numVertices);
	const size_t numFaces(scene.mesh.faces.GetSize()), numViews(images.GetSize());
	// the rasterizer's spatial face order (see bFacesOrdered)
	std::vector<uint32_t> order;
	SpatialFaceOrder(scene.mesh, order);
	std::vector<Face> ordered(numFaces);
	for (size_t i = 0; i < numFaces; ++i)
		ordered[i] = scene.mesh.faces[order[i]];
	if (!upload(faceHist[0], ordered, "the ordered faces") || !upload(faceHist[1], order, "the face order"))
		return;
	bFacesOrdered = true;
	if (!Ensure(terms, sizeof(float)*layout.size, "the terms") ||
		!Ensure(faceAcc, sizeof(float)*3*numFaces, "the face accumulators") ||
		!Ensure(facePixels, sizeof(float)*numFaces, "the face accumulators") ||
		!Ensure(faceFoot, sizeof(float)*numFaces, "the face accumulators") ||
		!Ensure(dirWord, sizeof(uint32_t)*numVertices, "the direction words") ||
		!Ensure(vertexCount, sizeof(uint32_t)*numVertices, "the direction counts") ||
		!Ensure(ownerBits, sizeof(uint32_t)*OwnerWords()*numViews, "the owner bits") ||
		!Ensure(ownerCounts, sizeof(uint32_t)*OwnerParts, "the owner counts") ||
		!Ensure(ownerOffsets, sizeof(uint32_t)*(OwnerParts+1), "the owner offsets") ||
		!Ensure(ownerTiles, sizeof(uint32_t)*SortChunks*MaxTileBuckets, "the owner tiles") ||
		!Ensure(ownerList, sizeof(uint32_t)*numFaces, "the owner list") ||
		!Ensure(ownerListSorted, sizeof(uint32_t)*numFaces, "the sorted owner list"))
		return;
	const cl_uint zero(0);
	CL_CHECK(clEnqueueFillBuffer(queue, ownerBits.mem, &zero, sizeof(zero), 0, sizeof(uint32_t)*OwnerWords()*numViews, 0, NULL, NULL));
	termsHost.resize(layout.size);
}

// upload the current vertices (MeshRefineCUDA::ListCameraFaces, which rasterizes every view right away): the
// views are rasterized when a pass needs them (AcquireFaceMap), so the face maps of the previous vertices are
// only forgotten; the faces are the ones ListVertexFacesPre() uploaded
void MeshRefineCL::ListCameraFaces()
{
	ASSERT(views.size() == images.size()); // InitImages() prepared the views
	ASSERT(faces.size >= sizeof(Face)*scene.mesh.faces.size());
	if (!Upload(vertices, scene.mesh.vertices.GetData(), sizeof(Vertex)*scene.mesh.vertices.size(), "the vertices") ||
		!Ensure(vertexOutcodes, sizeof(uint8_t)*scene.mesh.vertices.size(), "the vertex outcodes"))
		return; // Failed()
	ReleaseFaceMaps();
}

void MeshRefineCL::ReleaseFaceMaps()
{
	faceMapPool.Clear(views.size());
	viewOwnerBits.assign(views.size(), 0);
	numRasterized = 0;
}

void MeshRefineCL::SlotPool::Grow(uint32_t numSlots)
{
	ASSERT(numSlots >= NumSlots());
	slotViews.resize(numSlots, NO_ID);
	slotNext.resize(numSlots, SIZE_MAX);
}
void MeshRefineCL::SlotPool::Clear(size_t numViews)
{
	std::fill(slotViews.begin(), slotViews.end(), NO_ID);
	std::fill(slotNext.begin(), slotNext.end(), SIZE_MAX);
	viewSlots.assign(numViews, NO_ID);
}
void MeshRefineCL::SlotPool::Restart(const std::vector<size_t>& firstUse)
{
	for (uint32_t s=0; s<NumSlots(); ++s)
		slotNext[s] = (slotViews[s] == NO_ID ? SIZE_MAX : firstUse[slotViews[s]]);
}
uint32_t MeshRefineCL::SlotPool::Acquire(uint32_t idxImage, size_t nextUse, bool& bLoad)
{
	ASSERT(idxImage < viewSlots.size() && NumSlots() > 0);
	uint32_t s(viewSlots[idxImage]);
	bLoad = (s == NO_ID);
	if (bLoad) {
		// a free slot, else the one whose view is needed again last; the views the running access holds are needed
		// again sooner than any other (the pass lists them around it), so they stay
		s = 0;
		for (uint32_t i=1; i<NumSlots(); ++i) {
			if (slotViews[s] == NO_ID)
				break;
			if (slotViews[i] == NO_ID || slotNext[i] > slotNext[s] || (slotNext[i] == slotNext[s] && slotViews[i] < slotViews[s]))
				s = i;
		}
		if (slotViews[s] != NO_ID)
			viewSlots[slotViews[s]] = NO_ID;
		slotViews[s] = idxImage;
		viewSlots[idxImage] = s;
	}
	slotNext[s] = nextUse;
	return s;
}

void MeshRefineCL::ViewAccesses::Plan(size_t numViews)
{
	nextUse.resize(views.size());
	firstUse.assign(numViews, SIZE_MAX);
	for (size_t i=views.size(); i-- > 0; ) {
		ASSERT(views[i] < numViews);
		nextUse[i] = firstUse[views[i]];
		firstUse[views[i]] = i;
	}
	pos = 0;
}

cl_mem MeshRefineCL::AcquireFaceMap(uint32_t idxImage, size_t nextUse, bool bOwnerBits)
{
	ASSERT(images[idxImage].IsValid());
	bool bLoad;
	const uint32_t s(faceMapPool.Acquire(idxImage, nextUse, bLoad));
	if (bLoad) {
		// the owner bits only at the view's first rasterization for these vertices (a face map rasterized again is the same)
		const bool bSetOwnerBits(bOwnerBits && !viewOwnerBits[idxImage]);
		ProjectMesh(idxImage, faceMaps[s].mem, bSetOwnerBits);
		if (bSetOwnerBits)
			viewOwnerBits[idxImage] = 1;
		++numRasterized;
	}
	// a pass that wants a view's owner bits asks for them at its first access of the view
	ASSERT(!bOwnerBits || viewOwnerBits[idxImage]);
	return faceMaps[s].mem;
}

void MeshRefineCL::AcquireImage(uint32_t idxImage, size_t nextUse)
{
	ASSERT(images[idxImage].IsValid());
	bool bLoad;
	const uint32_t s(imagePool.Acquire(idxImage, nextUse, bLoad));
	if (!bLoad)
		return;
	// non-blocking: this scale's host images stay until the next scale's InitImages(), which waits for the queue;
	// the kernels before on the in-order queue have read the slot's previous view
	const HostView& host = hostViews[hostCur][idxImage];
	const ImageSlot& slot = imageSlots[s];
	const size_t origin[3] = {0, 0, 0}, region[3] = {(size_t)host.image.cols, (size_t)host.image.rows, 1};
	ASSERT(host.image.cols <= slotSize.width && host.image.rows <= slotSize.height);
	CL_CHECK(clEnqueueWriteImage(queue, slot.image, CL_FALSE, origin, region, host.image.step, 0, host.image.ptr(), 0, NULL, NULL));
	if (NumImagePlanes() > 1)
		for (int i=0; i<2; ++i)
			CL_CHECK(clEnqueueWriteImage(queue, slot.imageGrad[i], CL_FALSE, origin, region, host.imageGrad[i].step, 0, host.imageGrad[i].ptr(), 0, NULL, NULL));
	++numUploaded;
}

// the vertices' outcodes list the faces that may be visible in the view, then over that list pass 1 elects per
// pixel the nearest depth, pass 2 the lowest face id at that depth, pass 3 the owner bits (see
// SceneRefineCL.cl); the face map is preset to NO_ID
// so that no pixel carries the view's previous rasterization forward. No depth map is kept: the kernels that
// need a pixel's depth recompute it from its face
void MeshRefineCL::ProjectMesh(uint32_t idxImage, cl_mem faceMap, bool bOwnerBits)
{
	const Image8U::Size& size = views[idxImage].size;
	const size_t area((size_t)size.area());
	ASSERT(area > 0 && projDepth.size >= sizeof(uint32_t)*area && faceMaps.front().size >= sizeof(FIndex)*area);
	const cl_uint noDepth(0xFFFFFFFFu), noFace(NO_ID), zero(0);
	CL_CHECK(clEnqueueFillBuffer(queue, projDepth.mem, &noDepth, sizeof(noDepth), 0, sizeof(uint32_t)*area, 0, NULL, NULL));
	CL_CHECK(clEnqueueFillBuffer(queue, faceMap, &noFace, sizeof(noFace), 0, sizeof(FIndex)*area, 0, NULL, NULL));
	CL_CHECK(clEnqueueFillBuffer(queue, faceListCount.mem, &zero, sizeof(zero), 0, sizeof(zero), 0, NULL, NULL));
	CL_CHECK(clEnqueueFillBuffer(queue, bigCount.mem, &zero, sizeof(zero), 0, sizeof(zero), 0, NULL, NULL));
	const ClCamera cam(MakeCLCamera(images[idxImage].camera, size));
	const cl_uint numFaces((cl_uint)scene.mesh.faces.GetSize());
	ASSERT(numFaces > 0);
	const cl_uint listCapacity((cl_uint)(faceList.size / sizeof(uint32_t)));
	const size_t listItems(MINF((size_t)numFaces, RasterGrid));
	const cl_uint numVertices((cl_uint)scene.mesh.vertices.GetSize());
	ASSERT(vertexOutcodes.size >= sizeof(uint8_t)*numVertices);
	Launch(kVertexOutcodes, numVertices, vertices.mem, vertexOutcodes.mem, cam, numVertices);
	// the faces in spatial order and their ids, or (the meshes of the preparation) the faces themselves in id order
	ASSERT(!bFacesOrdered || (faceHist[0].size >= sizeof(Face)*numFaces && faceHist[1].size >= sizeof(uint32_t)*numFaces));
	const cl_uint ordered(bFacesOrdered ? 1u : 0u);
	Launch(kListFaceCandidates, numFaces, bFacesOrdered ? faceHist[0].mem : faces.mem, bFacesOrdered ? faceHist[1].mem : faces.mem, ordered,
		vertexOutcodes.mem, faceList.mem, faceListCount.mem, listCapacity, numFaces);
	// each pass, then its Big kernel over the big faces pass 1 listed
	const size_t bigItems(BigGroups*64); // 64 = RASTER_GROUP, the work-group of Launch
	Launch(kProjectMeshDepth, listItems, vertices.mem, faces.mem, projDepth.mem, faceList.mem, faceListCount.mem, listCapacity,
		bigList.mem, bigCount.mem, bigCapacity, cam, numFaces);
	Launch(kProjectMeshDepthBig, bigItems, vertices.mem, faces.mem, projDepth.mem, bigList.mem, bigCount.mem, bigCapacity, cam);
	Launch(kProjectMeshFace, listItems, vertices.mem, faces.mem, projDepth.mem, faceMap, faceList.mem, faceListCount.mem, listCapacity,
		bigCount.mem, bigCapacity, cam, numFaces);
	Launch(kProjectMeshFaceBig, bigItems, vertices.mem, faces.mem, projDepth.mem, faceMap, bigList.mem, bigCount.mem, bigCapacity, cam);
	if (bOwnerBits) {
		const size_t numWords(OwnerWords());
		ASSERT(ownerBits.size >= sizeof(uint32_t)*numWords*(idxImage+1));
		CL_CHECK(clEnqueueFillBuffer(queue, ownerBits.mem, &zero, sizeof(zero), sizeof(uint32_t)*numWords*idxImage, sizeof(uint32_t)*numWords, 0, NULL, NULL));
		const cl_uint ownerOffset((cl_uint)(numWords*idxImage));
		Launch(kProjectMeshOwners, listItems, vertices.mem, faces.mem, faceMap, ownerBits.mem, ownerOffset,
			faceList.mem, faceListCount.mem, listCapacity, bigCount.mem, bigCapacity, cam, numFaces);
		Launch(kProjectMeshOwnersBig, bigItems, vertices.mem, faces.mem, faceMap, ownerBits.mem, ownerOffset,
			bigList.mem, bigCount.mem, bigCapacity, cam);
	}
	Flush();
}

// for each face the one projected area the preparation and the decimation both read
// (MeshRefineCUDA::ListFaceAreas): per pair the rasterized pixel counts of its two views and their
// per-face min folded into the max over the pairs, on the device; only the reduced areas come down
void MeshRefineCL::ListFaceAreas(Mesh::AreaArr& maxAreas)
{
	ASSERT(maxAreas.IsEmpty());
	bFacesOrdered = false; // the histograms below overwrite the spatial face order, the rasterizations go in id order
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
	std::vector<PairIdx> sortedPairs(pairs.GetData(), pairs.GetData()+pairs.GetSize());
	std::sort(sortedPairs.begin(), sortedPairs.end(), [](const PairIdx& a, const PairIdx& b) {
		return a.i != b.i ? a.i < b.i : a.j < b.j;
	});
	// the face maps in pair order: the first view of a run of pairs once (its histogram stays), then each second view
	ViewAccesses accesses;
	uint32_t idxImageA(NO_ID);
	for (const PairIdx& pair: sortedPairs) {
		if (pair.i != idxImageA)
			accesses.views.push_back(idxImageA = pair.i);
		accesses.views.push_back(pair.j);
	}
	accesses.Plan(views.size());
	const auto histogram = [&](uint32_t idxImage, cl_mem hist) {
		const cl_mem faceMap(AcquireFaceMap(idxImage, accesses.Next(idxImage), false));
		CL_CHECK(clEnqueueFillBuffer(queue, hist, &zero, sizeof(zero), 0, histBytes, 0, NULL, NULL));
		const cl_uint numPixels((cl_uint)views[idxImage].size.area());
		Launch(kFaceHistogram, numPixels, faceMap, hist, numPixels);
	};
	idxImageA = NO_ID;
	const cl_uint nFaces(numFaces);
	for (const PairIdx& pair: sortedPairs) {
		ASSERT(pair.i < pair.j);
		if (pair.i != idxImageA)
			histogram(idxImageA = pair.i, histA);
		histogram(pair.j, histB);
		Launch(kReduceFaceAreasPair, numFaces, histA, histB, faceAreas.mem, nFaces);
		Flush();
	}
	ASSERT(accesses.pos == accesses.views.size());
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

// score mesh using photo-consistency and leave the raw per-vertex terms in `out`, pointing into termsHost
// (MeshRefineCUDA::ScoreMesh); the caller's stepper (MeshRefineStep, SceneRefineCommon.h) combines them into a
// step. The kernels are enqueued one by one on the in-order queue (no graphs in OpenCL); the evaluation waits for
// the length of each reference view's owner list (read while the view's pair-directions run) and for the terms
bool MeshRefineCL::ScoreMesh(MeshRefineStep::Terms& out)
{
	if (bFailed)
		return false;
	// the current vertices; the views are rasterized when the pair-directions below need them
	ListCameraFaces();
	if (bFailed)
		return false;
	// the terms that need nothing else: the face normals and the two smoothness terms
	ComputeNormalFaces();
	const VIndex numVertices(scene.mesh.vertices.GetSize());
	const TermsLayout layout(numVertices);
	ComputeSmoothnessGradient(numVertices);
	if (bFailed)
		return false;

	// clear this evaluation's accumulators: the per-vertex direction counts and the per-face slots (0, and the
	// FLT_MAX the footprint mins start from)
	const FIndex numFaces(scene.mesh.faces.GetSize());
	const cl_uint zero(0);
	const float maxFloat(FLT_MAX);
	CL_CHECK(clEnqueueFillBuffer(queue, vertexCount.mem, &zero, sizeof(zero), 0, sizeof(uint32_t)*numVertices, 0, NULL, NULL));
	CL_CHECK(clEnqueueFillBuffer(queue, faceAcc.mem, &zero, sizeof(zero), 0, sizeof(float)*3*numFaces, 0, NULL, NULL));
	CL_CHECK(clEnqueueFillBuffer(queue, facePixels.mem, &zero, sizeof(zero), 0, sizeof(float)*numFaces, 0, NULL, NULL));
	CL_CHECK(clEnqueueFillBuffer(queue, faceFoot.mem, &maxFloat, sizeof(maxFloat), 0, sizeof(float)*numFaces, 0, NULL, NULL));

	// this evaluation's pair-directions, grouped by reference view (in pair order inside a view): each view's
	// directions add their terms into its per-pixel sums, which are then accumulated into its faces once (by 32
	// directions at most, one bit each)
	std::vector<PairIdx> directions;
	directions.reserve(pairs.size()*(nAlternatePair == 0 ? 2 : 1));
	FOREACHPTR(pPair, pairs) {
		ASSERT(pPair->i < pPair->j);
		switch (nAlternatePair) {
		case 1:
			directions.emplace_back(iteration%2 ? PairIdx(pPair->j,pPair->i) : PairIdx(pPair->i,pPair->j));
			break;
		case 2:
			directions.emplace_back(pPair->i, pPair->j);
			break;
		case 3:
			directions.emplace_back(pPair->j, pPair->i);
			break;
		default:
			directions.emplace_back(pPair->i, pPair->j);
			directions.emplace_back(pPair->j, pPair->i);
		}
	}
	std::stable_sort(directions.begin(), directions.end(), [](const PairIdx& a, const PairIdx& b) { return a.i < b.i; });
	std::vector<std::pair<size_t,size_t>> groups; // the directions [first, last) of each accumulation
	for (size_t d=0; d<directions.size(); ) {
		const size_t first(d);
		for (uint32_t bit=0; bit<32 && d<directions.size() && directions[d].i == directions[first].i; ++bit)
			++d;
		groups.emplace_back(first, d);
	}
	// the order the face maps and images are needed in: each group's reference view, then each direction's view B and again
	// the reference view (both are held while the direction runs, and the reference view through its group); the
	// owner bits of every reference view, set at its first rasterization, whichever role it has then
	std::vector<uint8_t> isReference(views.size(), 0);
	for (const PairIdx& dir: directions)
		isReference[dir.i] = 1;
	ViewAccesses accesses;
	accesses.views.reserve(groups.size() + 2*directions.size());
	for (const auto& group: groups) {
		accesses.views.push_back(directions[group.first].i);
		for (size_t d=group.first; d<group.second; ++d) {
			accesses.views.push_back(directions[d].j);
			accesses.views.push_back(directions[d].i);
		}
	}
	accesses.Plan(views.size());
	// the images stay in their slots from the previous evaluation: their next use is now in this one
	imagePool.Restart(accesses.firstUse);
	numUploaded = 0;

	uint32_t numSlots(0);
	std::vector<uint32_t> groupOwners(iteration == 0 ? groups.size() : 0); // the owner list lengths, for the log
	for (size_t g=0; g<groups.size(); ++g) {
		const auto& group = groups[g];
		const uint32_t idxImageA(directions[group.first].i);
		const size_t nextA(accesses.Next(idxImageA));
		const cl_mem faceMapA(AcquireFaceMap(idxImageA, nextA, true));
		AcquireImage(idxImageA, nextA);
		ListOwners(idxImageA, groupOwners.empty() ? NULL : &groupOwners[g]);
		const View& viewA = views[idxImageA];
		const size_t area((size_t)viewA.size.area());
		CL_CHECK(clEnqueueFillBuffer(queue, gradSum.mem, &zero, sizeof(zero), 0, sizeof(float)*area, 0, NULL, NULL));
		CL_CHECK(clEnqueueFillBuffer(queue, dirBits.mem, &zero, sizeof(zero), 0, sizeof(uint32_t)*area, 0, NULL, NULL));
		CL_CHECK(clEnqueueFillBuffer(queue, dirWord.mem, &zero, sizeof(zero), 0, sizeof(uint32_t)*numVertices, 0, NULL, NULL));
		const ClCamera camA(MakeCLCamera(images[idxImageA].camera, viewA.size));
		LaunchPixels(kFaceDepth, viewA.size.width, viewA.size.height, vertices.mem, faces.mem, faceMapA, depthA.mem, camA);
		Launch(kPixelRays, (size_t)(viewA.size.width + viewA.size.height), raysA.mem, camA);
		for (size_t d=group.first; d<group.second; ++d) {
			const uint32_t idxImageB(directions[d].j);
			const size_t nextB(accesses.Next(idxImageB));
			AcquireFaceMap(idxImageB, nextB, isReference[idxImageB] != 0);
			AcquireImage(idxImageB, nextB);
			const size_t nextA(accesses.Next(idxImageA));
			AcquireFaceMap(idxImageA, nextA, true);
			AcquireImage(idxImageA, nextA);
			ProcessPair(idxImageA, idxImageB, numSlots, 1u << (uint32_t)(d - group.first));
		}
		AccumulateView(idxImageA);
	}
	ASSERT(accesses.pos == accesses.views.size());
	LaunchGroups(kReduceBlockSums, 1, statsBlockSums.mem, (cl_uint)numSlots, terms.mem, (cl_uint)layout.sums);
	Launch(kGatherVertexPhoto, numVertices, faces.mem, faceNormals.mem, vertexFacesCont.mem, vertexFacesSizes.mem, vertexFacesPointers.mem,
		faceAcc.mem, facePixels.mem, faceFoot.mem, vertexCount.mem, terms.mem,
		(cl_uint)layout.photoGrad, (cl_uint)layout.photoCount, (cl_uint)layout.footprint, (cl_uint)numVertices);
	CL_CHECK(clEnqueueReadBuffer(queue, terms.mem, CL_TRUE, 0, sizeof(float)*layout.size, termsHost.data(), 0, NULL, NULL));
	if (iteration == 0) {
		// the lengths were read before the terms on the in-order queue
		size_t numOwners(0);
		for (const uint32_t n: groupOwners)
			numOwners += n;
		DEBUG_EXTRA("OpenCL mesh refinement: %u faces, %u owner list entries (%.2f per face) in %u groups, %u rasterizations of %u views in %u face-map slots, %u image uploads in %u image slots",
			scene.mesh.faces.size(), (unsigned)numOwners, (double)numOwners/MAXF(scene.mesh.faces.size(), (FIndex)1), (unsigned)groups.size(),
			(unsigned)numRasterized, (unsigned)views.size(), faceMapPool.NumSlots(), (unsigned)numUploaded, imagePool.NumSlots());
	} else if (iteration == 1) {
		// the images stayed from the first evaluation
		DEBUG_EXTRA("OpenCL mesh refinement: next evaluation %u rasterizations, %u image uploads", (unsigned)numRasterized, (unsigned)numUploaded);
	}

	// S = sumRZ/sumR, the reliability-weighted mean of (1-ZNCC); sumR == 0 means no pair-direction contributed a
	// single masked pixel: S is left negative and the caller fails the refinement, like MeshRefine::ScoreMesh
	const float sumR(termsHost[layout.sums]), sumRZ(termsHost[layout.sums+1]);
	if (sumR > 0) {
		S = sumRZ/sumR;
		ASSERT(S >= 0 && S <= 2);
	} else {
		S = -1.f;
	}
	out.photoGrad = (const MeshRefineStep::Grad*)(termsHost.data() + layout.photoGrad);
	out.photoCount = termsHost.data() + layout.photoCount;
	out.footprint = termsHost.data() + layout.footprint;
	out.lap = (const MeshRefineStep::Grad*)(termsHost.data() + layout.lap);
	out.bilap = (const MeshRefineStep::Grad*)(termsHost.data() + layout.bilap);
	out.S = S;
	out.numVertices = numVertices;
	return true;
}

// one pair-direction: image B warped into A through the mesh, then the masked window statistics, the rejection
// gates, ZNCC and its derivative and the per-pixel photometric term into A's per-pixel sums
// (MeshRefineCUDA::ProcessPair); numSlots advances by the work-groups whose partials were written
void MeshRefineCL::ProcessPair(uint32_t idxImageA, uint32_t idxImageB, uint32_t& numSlots, uint32_t dirBit)
{
	const Image& imageDataA = images[idxImageA];
	const Image& imageDataB = images[idxImageB];
	ASSERT(imageDataA.IsValid() && imageDataB.IsValid());
	const View& viewA = views[idxImageA];
	const View& viewB = views[idxImageB];
	const ClCamera camA(MakeCLCamera(imageDataA.camera, viewA.size));
	const ClCamera camB(MakeCLCamera(imageDataB.camera, viewB.size));
	// a missing keep-mask is passed as some valid buffer and never read
	LaunchPixels(kImageMeshWarp, viewA.size.width, viewA.size.height, vertices.mem, faces.mem, depthA.mem, raysA.mem, FaceMap(idxImageB),
		viewA.keepMaskValid ? viewA.keepMask.mem : mask.mem, viewB.keepMaskValid ? viewB.keepMask.mem : mask.mem,
		(cl_int)viewA.keepMaskValid, (cl_int)viewB.keepMaskValid,
		mask.mem, imageAB.mem, camA, camB, ImageOf(idxImageB).image);
	// mode 1 and 3 sample image B itself and have no stencil images: B's image is passed in their place, unread
	const ImageSlot& slotB = ImageOf(idxImageB);
	const float RegularizationScale((float)((REAL)(imageDataA.avgDepth*imageDataB.avgDepth)/(imageDataA.camera.GetFocalLength()*imageDataB.camera.GetFocalLength())));
	LaunchTiles(kComputeWindowStats, viewA.size.width, viewA.size.height,
		mask.mem, gradSum.mem, dirBits.mem, (cl_uint)dirBit, statsBlockSums.mem, (cl_uint)(2*numSlots),
		ImageOf(idxImageA).image, imageAB.mem, faceNormals.mem, FaceMap(idxImageA), depthA.mem, raysA.mem, camA, camB,
		slotB.image, slotB.imageGrad[0] ? slotB.imageGrad[0] : slotB.image, slotB.imageGrad[1] ? slotB.imageGrad[1] : slotB.image,
		(cl_int)OPTREFINE::nImageGradient, RegularizationScale,
		(float)OPTREFINE::fGateMeanDiff, (float)OPTREFINE::fGateVarRatio);
	const uint32_t numGroups((uint32_t)(((viewA.size.width + 15)/16) * ((viewA.size.height + 15)/16)));
	ASSERT(statsBlockSums.size >= sizeof(float)*2*(numSlots + numGroups));
	numSlots += numGroups;
	Flush();
}

// the owner list of view A, compacted and sorted by tile from its owner bits (see CountOwners in SceneRefineCL.cl);
// its length stays on the device, and is read into *pCount (non-blocking, valid once the evaluation's terms are
// read) if given
void MeshRefineCL::ListOwners(uint32_t idxImageA, uint32_t* pCount)
{
	ASSERT(viewOwnerBits[idxImageA]);
	const cl_uint numWords((cl_uint)OwnerWords()), view(idxImageA), partWords((numWords + OwnerParts - 1) / OwnerParts);
	const cl_uint parts((numWords + partWords - 1) / partWords);
	ASSERT(parts > 0 && parts <= OwnerParts);
	LaunchGroups(kCountOwners, parts, ownerBits.mem, ownerCounts.mem, numWords, view, partWords);
	Launch(kScanViewCounts, 1, ownerCounts.mem, ownerOffsets.mem, parts);
	LaunchGroups(kCompactOwners, parts, ownerBits.mem, ownerOffsets.mem, ownerList.mem, numWords, view, partWords);
	LaunchGroups(kCountOwnerTiles, SortChunks, vertices.mem, faces.mem, cameras.mem, ownerOffsets.mem,
		ownerList.mem, ownerTiles.mem, (cl_int)tileShiftX, (cl_int)tileShiftY, view, parts);
	LaunchGroups(kScanOwnerTiles, 1, ownerTiles.mem, (cl_uint)SortChunks);
	LaunchGroups(kScatterOwnerTiles, SortChunks, vertices.mem, faces.mem, cameras.mem, ownerOffsets.mem,
		ownerList.mem, ownerListSorted.mem, ownerTiles.mem, (cl_int)tileShiftX, (cl_int)tileShiftY, view, parts);
	ownerParts = parts;
	if (pCount)
		CL_CHECK(clEnqueueReadBuffer(queue, ownerOffsets.mem, CL_FALSE, sizeof(uint32_t)*parts, sizeof(uint32_t), pCount, 0, NULL, NULL));
}

// the atomic-free accumulation over the faces view A owns, in tile order (see AccumulateFacePhoto in
// SceneRefineCL.cl), once after all of A's pair-directions of a group: one work-item per face of the mesh, those
// past the list's length (on the device) return at once
void MeshRefineCL::AccumulateView(uint32_t idxImageA)
{
	#ifdef _DEBUG
	// the list must be exactly the set bits of the view, in face order, and the sorted list a permutation of it
	{
		uint32_t numOwners(0);
		CL_CHECK(clEnqueueReadBuffer(queue, ownerOffsets.mem, CL_TRUE, sizeof(uint32_t)*ownerParts, sizeof(uint32_t), &numOwners, 0, NULL, NULL));
		ASSERT(numOwners <= scene.mesh.faces.size());
		const size_t numWords(OwnerWords());
		std::vector<uint32_t> bits(numWords), list(numOwners), sorted(numOwners);
		CL_CHECK(clEnqueueReadBuffer(queue, ownerBits.mem, CL_TRUE, sizeof(uint32_t)*numWords*idxImageA, sizeof(uint32_t)*numWords, bits.data(), 0, NULL, NULL));
		if (numOwners > 0) {
			CL_CHECK(clEnqueueReadBuffer(queue, ownerList.mem, CL_TRUE, 0, sizeof(uint32_t)*numOwners, list.data(), 0, NULL, NULL));
			CL_CHECK(clEnqueueReadBuffer(queue, ownerListSorted.mem, CL_TRUE, 0, sizeof(uint32_t)*numOwners, sorted.data(), 0, NULL, NULL));
		}
		uint32_t n(0);
		for (size_t w=0; w<numWords; ++w)
			for (uint32_t b=0; b<32; ++b)
				if ((bits[w] >> b) & 1u)
					ASSERT(n < numOwners && list[n++] == (uint32_t)(w*32+b));
		ASSERT(n == numOwners);
		std::sort(sorted.begin(), sorted.end());
		ASSERT(sorted == list);
	}
	#endif
	const View& viewA = views[idxImageA];
	const ClCamera camA(MakeCLCamera(images[idxImageA].camera, viewA.size));
	const cl_mem faceMap(FaceMap(idxImageA));
	const cl_uint zero(0);
	CL_CHECK(clEnqueueFillBuffer(queue, bigCount.mem, &zero, sizeof(zero), 0, sizeof(zero), 0, NULL, NULL));
	Launch(kAccumulateFacePhoto, scene.mesh.faces.size(), vertices.mem, faces.mem, ownerListSorted.mem, ownerOffsets.mem, ownerParts,
		faceMap, gradSum.mem, dirBits.mem, faceAcc.mem, facePixels.mem, faceFoot.mem,
		dirWord.mem, vertexCount.mem, bigList.mem, bigCount.mem, bigCapacity, camA);
	Launch(kAccumulateFacePhotoBig, BigGroups*64, vertices.mem, faces.mem, bigList.mem, bigCount.mem, bigCapacity,
		faceMap, gradSum.mem, dirBits.mem, faceAcc.mem, facePixels.mem, faceFoot.mem, dirWord.mem, vertexCount.mem, camA);
	Flush();
}
/*----------------------------------------------------------------*/



// S T R U C T S ///////////////////////////////////////////////////

// optimize mesh using photo-consistency: the OpenCL twin of Scene::RefineMeshCUDA (SceneRefineCUDA.cpp), the
// same validation and loop; false (reported) if the device is missing, the refinement does not fit its memory or
// asks for what the port does not do (planar-vertex removal), and the caller falls back to the CPU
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

	const auto ScaleOf = [&](unsigned s) { return POWI(fScaleStep, nScales-s-1); };
	const auto SigmaOf = [&](unsigned s) { return 0.09f*POWI(2.f, nScales-s)+0.15f; };
	// the image area of a scale and of the next ones relative to it
	const auto AreasOf = [&](unsigned nScale) {
		std::vector<float> areas;
		for (unsigned s=nScale; s<nScales; ++s)
			areas.push_back(s == nScale ? 1.f : SQUARE(ScaleOf(s)/ScaleOf(nScale)));
		return areas;
	};

	// what the refinement needs on the device, checked before any work
	{
		const size_t estimate(refine.DeviceMemoryEstimate(nMaxFaceArea, fDecimateMesh, ScaleOf(0), AreasOf(0)));
		VERBOSE("OpenCL mesh refinement: %.2f GB of device memory estimated, %.2f GB available",
			(double)estimate/(1024*1024*1024), (double)refine.DeviceMemoryBudget()/(1024*1024*1024));
		if (estimate > refine.DeviceMemoryBudget()) {
			VERBOSE("error: the OpenCL mesh refinement does not fit the device memory");
			return false;
		}
	}

	for (unsigned nScale=0; nScale<nScales; ++nScale) {
		DEBUG_ULTIMATE("Refine mesh at: %.2f image scale", ScaleOf(nScale));
		if (!refine.InitImages(ScaleOf(nScale), SigmaOf(nScale), AreasOf(nScale)))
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
		if (refine.Failed() || !refine.GrowPools())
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
	DEBUG_EXTRA("OpenCL mesh refinement: %.2f GB of device memory allocated, %.2f GB available",
		(double)refine.DeviceMemoryAllocated()/(1024*1024*1024), (double)refine.DeviceMemoryBudget()/(1024*1024*1024));
	return true;
} // RefineMeshCL
/*----------------------------------------------------------------*/

#pragma pop_macro("VERBOSE")

#endif // _USE_OPENCL
