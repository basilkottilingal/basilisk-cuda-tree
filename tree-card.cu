/**
# The driver of the grids cuda/quadtree and cuda/octree

See tree-card.h. Memory and copies use the basic functions of CUDA. The kernels
of qcc are text: they are compiled here with NVRTC, which is a part of CUDA. */

#include <string>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cuda.h>
#include <nvrtc.h>
#include "tree-gpu.cu"
#include "links.cuh"
#include "tree-card.h"

#define FRONT TREE_NCHILDREN            /* see FIELDS_FRONT in tree-grid.h */

static struct {
  TreeLinks links;
  bool mesh;                            /* is there a mesh on the card? */
  int cell [TREE_NLEVEL0];              /* copies of level 0 */
  Real * data;                          /* fields */
  int n;
  size_t size;
  double * reduced;                     /* on the card */
  int maxreduced, nreduced, nreductions;
  std::vector<double> * results;
  CardStats stats;
} _card;

/**
## The tree */

void card_mesh (Tree * t)
{
  if (!_card.mesh) {
    tree_update (t);
    gpu_links_upload (&_card.links, &t->links);
    _card.mesh = true;
    memcpy (_card.cell, t->cell, sizeof (_card.cell));
  }
  else {
    gpu_update_links (&_card.links, t);
    gpu_update_lists (&_card.links);
  }
  tree_commit (t);
}

void card_free_mesh (void)
{
  if (_card.mesh)
    gpu_links_free (&_card.links);
  memset (&_card.links, 0, sizeof (TreeLinks));
  _card.mesh = false;
}

const TreeLinks * card_links (void)
{
  return &_card.links;
}

/**
## The fields */

void card_fields (int n, size_t size)
{
  if (n <= _card.n && size == _card.size)
    return;
  /* some more scalars, not to do this for each new one */
  int max = _card.n && size == _card.size ? n + n/4 + 1 : n;
  Real * d;
  size_t total = max*size + FRONT;
  if (cudaMalloc (&d, total*sizeof (Real)) != cudaSuccess) {
    max = n, total = max*size + FRONT;
    if (cudaMalloc (&d, total*sizeof (Real)) != cudaSuccess) {
      fprintf (stderr, "tree-card.cu: not enough memory on the card for "
               "%d scalars of %zu values\n", n, size);
      exit (1);
    }
  }
  CUDA (cudaMemset (d, 0, total*sizeof (Real)));
  d += FRONT;
  size_t keep = size < _card.size ? size : _card.size;
  if (size == _card.size)
    CUDA (cudaMemcpy (d, _card.data, _card.n*size*sizeof (Real),
                      cudaMemcpyDeviceToDevice));
  else
    for (int s = 0; s < n && s < _card.n; s++)
      CUDA (cudaMemcpy (d + s*size, _card.data + s*_card.size,
                        keep*sizeof (Real), cudaMemcpyDeviceToDevice));
  if (_card.data)
    CUDA (cudaFree (_card.data - FRONT));
  _card.data = d, _card.n = max, _card.size = size;
}

void card_upload (int s, const Real * from, int n)
{
  CUDA (cudaMemcpy (_card.data + s*_card.size, from, n*sizeof (Real),
                    cudaMemcpyHostToDevice));
  _card.stats.up += n*sizeof (Real);
}

void card_download (Real * to, int s, int n)
{
  CUDA (cudaMemcpy (to, _card.data + s*_card.size, n*sizeof (Real),
                    cudaMemcpyDeviceToHost));
  _card.stats.down += n*sizeof (Real);
}

__global__ void fill_kernel (Real * f, size_t n, Real value)
{
  size_t i = blockIdx.x*(size_t) blockDim.x + threadIdx.x;
  if (i < n)
    f [i] = value;
}

void card_fill (int s, double value)
{
  fill_kernel<<<BLOCKS (_card.size), THREADS>>> (_card.data + s*_card.size,
                                                 _card.size, (Real) value);
  CUDA (cudaGetLastError ());
}

struct Copies { int cell [TREE_NLEVEL0], s [32]; };

/* one thread for each cell of level 0 and each scalar */
__global__ void copies_kernel (Real * data, size_t size, Copies c, int n)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x, id = i % TREE_NLEVEL0;
  if (i < n*TREE_NLEVEL0 && c.cell [id] >= 0 && c.cell [id] != id) {
    Real * f = data + c.s [i/TREE_NLEVEL0]*size;
    f [id] = f [c.cell [id]];
  }
}

void card_copies (const int * s, int n)
{
  Copies c;
  memcpy (c.cell, _card.cell, sizeof (c.cell));
  for (; n > 0; n -= 32, s += 32) {
    int m = n < 32 ? n : 32;
    memcpy (c.s, s, m*sizeof (int));
    copies_kernel<<<BLOCKS (m*TREE_NLEVEL0), THREADS>>> (_card.data, _card.size,
                                                         c, m);
  }
  CUDA (cudaGetLastError ());
}

/**
## The kernels */

#define DRIVER(call) do { CUresult e = (call); if (e != CUDA_SUCCESS) {      \
  const char * s = "unknown error"; cuGetErrorString (e, &s);                \
  fprintf (stderr, "%s:%d: %s\n", __FILE__, __LINE__, s);                    \
  exit (1); } } while (0)

#define NVRTC(call) do { nvrtcResult e = (call); if (e != NVRTC_SUCCESS) {   \
  fprintf (stderr, "%s:%d: %s\n", __FILE__, __LINE__,                        \
           nvrtcGetErrorString (e));                                         \
  exit (1); } } while (0)

/* The headers which the kernels include: tree-card-headers.c */
extern "C" {
  extern const char tree_kernel_text [], tree_range_text [], tree_links_text [],
    tree_common_text [], nano_vdb_text [];
}

static const char * header_names [] = {
  "tree-kernel.h", "tree-range.h", "tree-links.h", "tree-cuda-common.h",
  "nano-vdb.h", "stdint.h", "stddef.h"
};

static const char * header_texts [] = {
  tree_kernel_text, tree_range_text, tree_links_text, tree_common_text,
  nano_vdb_text,
  "typedef unsigned char uint8_t; typedef unsigned short uint16_t;\n"
  "typedef unsigned int uint32_t; typedef unsigned long long uint64_t;\n",
  "\n"
};

#define NHEADERS ((int) (sizeof (header_names)/sizeof (header_names [0])))

/* The code for this card. PTX would be older and simpler, but the text made by
   a new toolkit is refused by an older driver: a CUBIN has no such problem */
static bool compile (const std::string & source,
                     const std::vector<std::string> & options,
                     std::vector<char> & binary)
{
  nvrtcProgram program;
  NVRTC (nvrtcCreateProgram (&program, source.c_str (), "kernel.cu", NHEADERS,
                             header_texts, header_names));
  std::vector<const char *> o;
  for (size_t i = 0; i < options.size (); i++)
    o.push_back (options [i].c_str ());
  bool ok = nvrtcCompileProgram (program, (int) o.size (), o.data ())
    == NVRTC_SUCCESS;
  if (!ok) {
    size_t size;
    NVRTC (nvrtcGetProgramLogSize (program, &size));
    std::vector<char> log (size + 1);
    NVRTC (nvrtcGetProgramLog (program, log.data ()));
    fprintf (stderr, "%s", log.data ());
  }
  else {
    size_t size;
    NVRTC (nvrtcGetCUBINSize (program, &size));
    binary.resize (size);
    NVRTC (nvrtcGetCUBIN (program, binary.data ()));
  }
  NVRTC (nvrtcDestroyProgram (&program));
  return ok;
}

/* A folder which nobody else can write to, or "" */
static std::string cache_folder (void)
{
  const char * tmp = getenv ("TMPDIR");
  std::string folder = std::string (tmp && *tmp ? tmp : "/tmp") +
    "/tree-kernels-" + std::to_string ((long) getuid ());
  struct stat st;
  mkdir (folder.c_str (), 0700);
  if (lstat (folder.c_str (), &st) || !S_ISDIR (st.st_mode) ||
      st.st_uid != getuid () || (st.st_mode & 022))
    return "";
  return folder;
}

/* A file is: the length of the text, the text, the code. The whole text is
   compared, so another kernel is never taken by mistake */
static bool cache_read (const std::string & file, const std::string & text,
                        std::vector<char> & binary)
{
  FILE * fp = fopen (file.c_str (), "rb");
  if (!fp)
    return false;
  size_t n = 0;
  bool ok = fread (&n, sizeof (n), 1, fp) == 1 && n == text.size ();
  if (ok) {
    std::vector<char> t (n);
    ok = fread (t.data (), 1, n, fp) == n && !memcmp (t.data (), text.data (), n);
    char buffer [4096];
    size_t m;
    while (ok && (m = fread (buffer, 1, sizeof (buffer), fp)) > 0)
      binary.insert (binary.end (), buffer, buffer + m);
  }
  fclose (fp);
  return ok && !binary.empty ();
}

static void cache_write (const std::string & file, const std::string & text,
                         const std::vector<char> & binary)
{
  std::string part = file + "." + std::to_string ((long) getpid ());
  FILE * fp = fopen (part.c_str (), "wb");
  if (!fp)
    return;
  size_t n = text.size ();
  bool ok = fwrite (&n, sizeof (n), 1, fp) == 1 &&
    fwrite (text.data (), 1, n, fp) == n &&
    fwrite (binary.data (), 1, binary.size (), fp) == binary.size ();
  ok = fclose (fp) == 0 && ok;
  /* another program sees the whole file, or nothing */
  if (!ok || rename (part.c_str (), file.c_str ()))
    unlink (part.c_str ());
}

void * card_compile (const char * source, const char * name)
{
  std::vector<std::string> options;
  cudaDeviceProp p;
  int device;
  CUDA (cudaGetDevice (&device));
  CUDA (cudaGetDeviceProperties (&p, device));
  options.push_back ("-arch=sm_" + std::to_string (p.major) +
                     std::to_string (p.minor));
  options.push_back ("-std=c++17");
  options.push_back ("-default-device");
  options.push_back ("-diag-suppress=177,550");      /* variables not used */
  options.push_back ("-Ddimension=" + std::to_string (dimension));
  options.push_back ("-DTREE_MAX_DEPTH=" + std::to_string (TREE_MAX_DEPTH));
  options.push_back ("-DBGHOSTS=" + std::to_string (BGHOSTS));
#ifdef SINGLE_PRECISION
  options.push_back ("-DSINGLE_PRECISION=1");
#endif

  std::string text;
  for (size_t i = 0; i < options.size (); i++)
    text += options [i] + "\n";
  for (int i = 0; i < NHEADERS; i++)
    text += header_texts [i];
  /* without the "// #line" comments, which have the folder of the program */
  for (const char * s = source, * end; *s; s = end) {
    end = strchr (s, '\n');
    end = end ? end + 1 : s + strlen (s);
    if (strncmp (s, "// #line", 8))
      text.append (s, end - s);
  }
  uint64_t hash = 14695981039346656037ULL;                      /* FNV-1a */
  for (size_t i = 0; i < text.size (); i++)
    hash = (hash ^ (unsigned char) text [i])*1099511628211ULL;
  char hex [20];
  snprintf (hex, sizeof (hex), "%016llx", (unsigned long long) hash);

  std::string folder = cache_folder (), file = folder + "/" + hex;
  std::vector<char> binary;
  if (!folder.empty () && cache_read (file, text, binary))
    _card.stats.cached++;
  else {
    binary.clear ();
    if (!compile (source, options, binary))
      return NULL;
    _card.stats.compiled++;
    if (!folder.empty ())
      cache_write (file, text, binary);
  }

  /* cudaMalloc() and cudaGetDevice() have made the context: NVRTC kernels and
     normal ones share it */
  void * p0;
  CUDA (cudaMalloc (&p0, 1));
  CUDA (cudaFree (p0));
  CUmodule module;
  CUfunction kernel;
  DRIVER (cuModuleLoadData (&module, binary.data ()));
  DRIVER (cuModuleGetFunction (&kernel, module, name));
  return kernel;
}

void card_run (void * kernel, TreeKernel * k, void ** args)
{
  int nblocks = BLOCKS (tree_range_size (&k->range));
  _card.nreduced = nblocks, _card.nreductions = k->nreductions;
  if (nblocks == 0)
    return;
  if (nblocks*k->nreductions > _card.maxreduced) {
    _card.maxreduced = 2*nblocks*k->nreductions;
    renew (&_card.reduced, _card.maxreduced);
  }
  k->data = _card.data, k->size = _card.size;
  k->links = _card.links;
  k->reduced = _card.reduced;
  DRIVER (cuLaunchKernel ((CUfunction) kernel, nblocks, 1, 1, THREADS, 1, 1, 0,
                          NULL, args, NULL));
  _card.stats.launches++;
}

double card_reduction (int i, char op, double value)
{
  if (!_card.results)
    _card.results = new std::vector<double>;
  std::vector<double> & r = *_card.results;
  int n = _card.nreduced*_card.nreductions;
  if (n == 0)
    return value;
  if (i == 0) {                         /* all of them at once */
    r.resize (n);
    CUDA (cudaMemcpy (r.data (), _card.reduced, n*sizeof (double),
                      cudaMemcpyDeviceToHost));
  }
  for (; i < n; i += _card.nreductions)
    value = op == '+' ? value + r [i] :
      op == 'm' ? fmin (value, r [i]) : fmax (value, r [i]);
  return value;
}

void card_wait (void)
{
  CUDA (cudaDeviceSynchronize ());
}

CardStats card_stats (void)
{
  return _card.stats;
}
