/**
# Kernels: from the text of qcc to the card

The second half of [tree-grid-gpu.h](), after cartesian-common.h which has the
list of the functions which can be called in kernels.

A kernel is made of: tree-kernel.h, a few definitions, the constants, the fields
and their attributes, the functions which are called, and the body written by qcc.

    -DPRINTKERNEL=1        prints each new kernel
    -DPRINTKERNELERROR=1   only those which cannot be compiled
    -DPRINTNKERNELS=1      a summary at the end */

@include <ctype.h>

/**
## A text which grows */

typedef struct { char * s; size_t n, max; } Text;

static void text_add (Text * t, const char * format, ...)
{
  for (;;) {
    va_list ap;
    va_start (ap, format);
    size_t room = t->max - t->n;
    int n = vsnprintf (t->s ? t->s + t->n : NULL, room, format, ap);
    va_end (ap);
    if ((size_t) n < room) {
      t->n += n;
      return;
    }
    t->max = 2*(t->n + n) + 1024;
    t->s = sysrealloc (t->s, t->max);
  }
}

static void text_free (Text * t) { sysfree (t->s); *t = (Text){0}; }

/**
## Functions

qcc registers all the functions when the program starts, with the variables they
use. For an array, `data` points to its dimensions, which only exist during this
call: they are copied here. */

static void register_function_arrays (void (* ptr) (void), const char * name,
				      const char * kernel, const void * externals)
{
  register_function (ptr, name, kernel, externals);
  for (External * g = _get_function ((long) ptr)->externals; g && g->name; g++)
    if (g->data && g->type != sym_function_definition &&
	g->type != sym_function_declaration) {
      int n = 0, * d = g->data;
      while (d[n] > 0)
	n++;
      g->data = sysmalloc ((n + 1)*sizeof (int));
      memcpy (g->data, d, (n + 1)*sizeof (int));
    }
}
@define register_function(ptr,name,kernel,externals) register_function_arrays (ptr,name,kernel,externals)

/**
## The beginning of each kernel */

#define GPU_XSTR(a) GPU_STR(a)
#define GPU_STR(a) #a

#if SINGLE_PRECISION
# define GPU_REAL "float"
# define GPU_VEC2 "vec2"
# define GPU_VEC3 "vec3"
#else
# define GPU_REAL "double"
# define GPU_VEC2 "dvec2"
# define GPU_VEC3 "dvec3"
#endif

static const char kernel_preamble[] =
  "#define TREE_KERNEL_CODE 1\n"
  "#include \"tree-kernel.h\"\n"
  "typedef unsigned int uint;\n"
  "struct ivec2 { int x, y; };\n"
  "struct ivec3 { int x, y, z; };\n"
  "struct dvec2 { double x, y; };\n"
  "struct dvec3 { double x, y, z; };\n"
  "struct vec2 { float x, y; __device__ operator dvec2() const { return {x, y}; } };\n"
  "struct vec3 { float x, y, z; __device__ operator dvec3() const { return {x, y, z}; } };\n"
  "struct vec4 { float r, g, b, a; };\n"
  "inline int clamp (int x, int a, int b) { return max(a, min(x, b)); }\n"
  "#define real " GPU_REAL "\n"
  "#define coord " GPU_VEC3 "\n"
#if dimension == 2
  "#define _coord " GPU_VEC2 "\n"
  "#define ivec ivec2\n"
#else
  "#define _coord " GPU_VEC3 "\n"
  "#define ivec ivec3\n"
#endif
  "struct scalar { int i, index; };\n"
#if dimension == 2
  "struct vector { scalar x, y; };\n"
  "struct tensor { vector x, y; };\n"
  "struct Point { int i, j, level, id, axis; };\n"
  "const real z = 0.;\n"
#else
  "struct vector { scalar x, y, z; };\n"
  "struct tensor { vector x, y, z; };\n"
  "struct Point { int i, j, k, level, id, axis; };\n"
#endif
  "const int ig = 0, jg = 0, kg = 0;\n"
  /* the context: see tree-kernel.h */
  "#define _GLOB0_ _ctx_\n"
  "#define _GLOB_ _ctx_,\n"
  "#define _GLOB_PARAMS0_ const struct _Ctx_ * _ctx_\n"
  "#define _GLOB_PARAMS_ _GLOB_PARAMS0_,\n"
  "#define _GLOB_VAL_(x) (_ctx_->x)\n"
  "#define _LOC_VAL_(x) (_local_.x)\n"
  "#define _TREE_ (&_ctx_->_k.links)\n"
  /* fields */
  "#define _data_val(s,id) _ctx_->_k.data[(s)*_ctx_->_k.size + (id)]\n"
  "#define _index(a,m) ((a).i)\n"
  "#define valt(s,k,l,m) _data_val((s).i, _tree_at (_TREE_, point.id, k,l,m))\n"
  /* the third index is not even read in 2D, as in Basilisk: curvature.h uses
     child.z there, which does not exist */
#if dimension == 2
  "#define fine(s,k,l,m) _data_val((s).i, _tree_fine (_TREE_, point.id, k,l,0))\n"
  "#define coarse(s,k,l,m) _data_val((s).i, _tree_coarse (_TREE_, point.id, k,l,0))\n"
#else
  "#define fine(s,k,l,m) _data_val((s).i, _tree_fine (_TREE_, point.id, k,l,m))\n"
  "#define coarse(s,k,l,m) _data_val((s).i, _tree_coarse (_TREE_, point.id, k,l,m))\n"
#endif
  "#define _NVARMAX 65536\n"
  "#define is_constant(v) ((v).i >= _NVARMAX)\n"
  "#define val(s,k,l,m) ((s).i < _NVARMAX ? valt(s,k,l,m)"
  " : _ctx_->_constant[clamp((s).i - _NVARMAX,0,_nconst - 1)])\n"
  "#define val_out_(s,k,l,m) valt(s,k,l,m)\n"
  "#define diagonalize(a)\n"
  "#define val_diagonal(s,i,j,k) real((i) == 0 && (j) == 0 && (k) == 0)\n"
  "#define _attr(s,member) (_attr[(s).index].member)\n"
  /* cells */
  /* qcc adds the context as the first argument of these functions */
  "#define neighbor(...) _cell_at (point.id, __VA_ARGS__)\n"
  "#define child(...) _cell_fine (point.id, __VA_ARGS__)\n"
  "#define aparent(...) _cell_coarse (point.id, __VA_ARGS__)\n"
  "#define allocated(...) (_id_at (point.id, __VA_ARGS__) >= 0)\n"
  "#define allocated_child(...) (_id_fine (point.id, __VA_ARGS__) >= 0)\n"
  "#define neighborp(...) _point_at (point, __VA_ARGS__)\n"
  /* lists */
  "#define forin(type,s,list) for (int _i = 0; _i < int(sizeof(list)/sizeof(type)) - 1; _i++)"
  " { type s = list[_i];\n"
  "#define forin2(a,b,c,d) for (int _i = 0; _i < int(sizeof(c)/sizeof(a)) - 1; _i++)"
  " { a = c[_i]; b = d[_i];\n"
  "#define forin3(a,b,e,c,d,f) for (int _i = 0; _i < int(sizeof(c)/sizeof(a)) - 1; _i++)"
  " { a = c[_i]; b = d[_i]; e = f[_i];\n"
  "#define endforin() }\n"
  "#define endforin2() }\n"
  "#define endforin3() }\n"
  /* other names */
  "#define _GHOSTS_ " GPU_XSTR(GHOSTS) "\n"
  "#define dimensional(x)\n"
  "#define NOT_UNUSED(x)\n"
  "#define ast_pointer(x) (x)\n"
  "#ifndef NULL\n#define NULL 0\n#endif\n"
  "#define pi 3.14159265358979\n"
  "#define nodata ((real) 1e30f)\n";              /* as in common.h */

#if SINGLE_PRECISION
/* A kernel which calculates in double precision: see use_double() */
static const char kernel_double[] =
  "#if TREE_DOUBLE\n"
  "#undef real\n"
  "#undef coord\n"
  "#undef _coord\n"
  "#define real double\n"
  "#define coord dvec3\n"
#if dimension == 2
  "#define _coord dvec2\n"
#else
  "#define _coord dvec3\n"
#endif
  "#endif\n";
#endif

/* After the definition of the context, struct _Ctx_ */
#define GPU_FN(type) "static __forceinline__ " type " "
#define GPU_ARGS "(int id, const _Ctx_ * _ctx_, int i, int j, int k)"

static const char kernel_functions[] =
  GPU_FN("int") "_id_at " GPU_ARGS " { return _tree_at (_TREE_, id, i,j,k); }\n"
  GPU_FN("int") "_id_fine " GPU_ARGS " { return _tree_fine (_TREE_, id, i,j,k); }\n"
  GPU_FN("Cell") "_cell_at " GPU_ARGS
  " { return _tree_cell (_TREE_, _tree_at (_TREE_, id, i,j,k)); }\n"
  GPU_FN("Cell") "_cell_fine " GPU_ARGS
  " { return _tree_cell (_TREE_, _tree_fine (_TREE_, id, i,j,k)); }\n"
  GPU_FN("Cell") "_cell_coarse " GPU_ARGS
  " { return _tree_cell (_TREE_, _tree_coarse (_TREE_, id, i,j,k)); }\n"
  GPU_FN("Point") "_point_at (Point p, const _Ctx_ * _ctx_, int i, int j, int k)\n"
  " { p.id = _tree_at (_TREE_, p.id, i,j,k); p.i += i; p.j += j;"
#if dimension == 3
  " p.k += k;"
#endif
  " return p; }\n"
  GPU_FN("int") "_tree_first_child (const _Ctx_ * _ctx_, int id)\n"
  " { return id < 0 ? -1 : _TREE_->child[id]; }\n"
  GPU_FN("int") "_tree_parent_id (const _Ctx_ * _ctx_, int id)\n"
  " { return id < 0 ? -1 : tree_parent (_TREE_, id); }\n"
  GPU_FN("int") "_tree_out (const _Ctx_ * _ctx_, int i, int level, int axis)\n"
  " { return _tree_outside (_TREE_, i, level, axis); }\n";

/**
## Types and values of the variables used by a kernel */

static const char * type_string (const External * g)
{
  switch (g->type) {
  case sym_DOUBLE: return "real";
  case sym_FLOAT: return "float";
  case sym_function_declaration: case sym_enumeration_constant:
  case sym_INT: case sym_LONG: return "int";
  case sym_BOOL: return "bool";
  case sym_SCALAR: return "scalar";
  case sym_VECTOR: return "vector";
  case sym_TENSOR: return "tensor";
  case sym_COORD: return "coord";
  case sym__COORD: return "_coord";
  case sym_VEC4: return "vec4";
  case sym_IVEC: return "ivec";
  }
  return NULL;
}

/* number of values in the memory of the program, and their type */
static int variable_length (const External * g)
{
  int n = 1;
  for (int * d = g->data; d && *d > 0; d++)
    n *= *d;
  switch (g->type) {
  case sym_COORD: return 3*n;
  case sym__COORD: return dimension*n;
  case sym_VEC4: return 4*n;
  }
  return n;
}

static size_t variable_align (const External * g)
{
  switch (g->type) {
  case sym_INT: case sym_LONG: return sizeof (int);
  case sym_BOOL: return sizeof (bool);
  case sym_FLOAT: case sym_VEC4: return sizeof (float);
  }
  return sizeof (real);
}

/* The same rules as is_external_variable(), but without assert() */
static bool is_argument (const External * g)
{
  if (g->name[0] == '.' || g->reduct == '+' || is_external_constant (g) ||
      !is_normal_variable (g))
    return false;
  switch (g->type) {
  case sym_INT: case sym_LONG: case sym_FLOAT: case sym_DOUBLE:
  case sym__COORD: case sym_COORD: case sym_BOOL: case sym_VEC4: return true;
  }
  return false;
}

/* The variable which is the position in foreach_region() */
static inline bool is_sample (const External * g, const LoopRegion * region)
{
  return region->sample && g->pointer == region->sample && g->type == sym_COORD;
}

static void write_declaration (Text * t, const External * g)
{
  text_add (t, "%s %s%s", type_string (g), g->name, g->reduct ? "_in_" : "");
  for (int * d = g->data; d && *d > 0; d++)
    text_add (t, "[%d]", *d);
}

/* Copies the value of g in a buffer, as the kernel expects it */
static size_t write_argument (char * buffer, size_t n, const External * g)
{
  size_t align = variable_align (g);
  int len = variable_length (g);
  n = (n + align - 1)/align*align;
  if (buffer)
    for (int i = 0; i < len; i++) {
      char * p = buffer + n + i*align;
      switch (g->type) {
      case sym_INT: memcpy (p, (int *) g->pointer + i, align); break;
      case sym_LONG: *((int *) p) = ((long *) g->pointer)[i]; break;
      case sym_BOOL: memcpy (p, (bool *) g->pointer + i, align); break;
      case sym_FLOAT: case sym_VEC4:
	memcpy (p, (float *) g->pointer + i, align); break;
      default: *((real *) p) = ((double *) g->pointer)[i];
      }
    }
  return n + len*align;
}

static void write_scalar (Text * t, scalar s)
{
  text_add (t, "{%d,%d}", s.i, s.i < 0 || is_constant(s) ? 0 : s.gpu.index - 1);
}

static void write_vector (Text * t, vector v)
{
  text_add (t, "{");
  write_scalar (t, v.x);
  text_add (t, ",");
  write_scalar (t, v.y);
#if dimension == 3
  text_add (t, ",");
  write_scalar (t, v.z);
#endif
  text_add (t, "}");
}

static void write_tensor (Text * t, tensor a)
{
  text_add (t, "{");
  write_vector (t, a.x);
  text_add (t, ",");
  write_vector (t, a.y);
#if dimension == 3
  text_add (t, ",");
  write_vector (t, a.z);
#endif
  text_add (t, "}");
}

/* number of fields in a list, or 1 */
static int list_size (const External * g)
{
  int n = 0;
  if (g->nd != 1)
    return 1;
  if (g->type == sym_SCALAR) {
    for (scalar s in (scalar *) g->pointer) n++;
  }
  else if (g->type == sym_VECTOR) {
    for (vector v in (vector *) g->pointer) n++;
  }
  else
    for (tensor a in (tensor *) g->pointer) n++;
  return n;
}

static void write_field (Text * t, const External * g, int i)
{
  if (g->type == sym_SCALAR)
    write_scalar (t, ((scalar *) g->pointer)[i]);
  else if (g->type == sym_VECTOR)
    write_vector (t, ((vector *) g->pointer)[i]);
  else
    write_tensor (t, ((tensor *) g->pointer)[i]);
}

static void write_fields (Text * t, const External * g)
{
  int n = list_size (g);
  text_add (t, "const %s %s", type_string (g), g->name);
  if (g->nd == 0) {
    text_add (t, " = ");
    write_field (t, g, 0);
  }
  else {
    /* the last one is never used: an array cannot be empty */
    text_add (t, "[%d] = {", n + 1);
    for (int i = 0; i < n; i++) {
      write_field (t, g, i);
      text_add (t, ",");
    }
    text_add (t, "{}}");
  }
  text_add (t, ";\n");
}

static bool is_void_function (const char * code)
{
  /* the first line is a comment: // #line ... */
  while (*code && *code != '/') code++;
  while (*code && *code != '\n') code++;
  while (*code && strchr ("\n\r\t ", *code)) code++;
  return !strncmp (code, "void ", 5);
}

/* The function which is the attribute g of s, if there is one */
static External * attribute_function (const External * g, scalar s)
{
  void * p = *((void **)(((char *) &_attribute[s.i]) + g->nd));
  return p ? _get_function ((long) p) : NULL;
}

static void write_external (Text * t, const External * g)
{
  if (g->name[0] == '.') {
    if (g->type == sym_function_declaration) {

      /**
      A function which is an attribute, for example `s.prolongation`: the calls
      are done through a list of tests on its number. */

      text_add (t, "#define _attr_%s(s,args) (", g->name + 1);
      foreach_function (f, f->used = false);
      for (scalar s in baseblock)
	if (s.gpu.index) {
	  External * f = attribute_function (g, s);
	  if (f && !f->used) {
	    f->used = true;
	    text_add (t, "_attr(s,%s) == %d ? (%s args%s) : ", g->name + 1, f->nd,
		      f->name, is_void_function (f->data) ? ",0" : "");
	  }
	}
      text_add (t, "0)\n");
    }
  }
  else if (g->type == sym_function_definition) {
    External * f = _get_function ((long) g->pointer);
    text_add (t, "\n%s\nconst int _p%s = %d;\n", (char *) f->data, g->name, f->nd);
  }
  else if (g->type == sym_function_declaration) {
    External * f = _get_function ((long) g->pointer);
    text_add (t, "const int %s = %d;\n#define _f%s(args) (%s args)\n",
	      g->name, f->nd, g->name, f->name);
  }
  else if (g->type == sym_SCALAR || g->type == sym_VECTOR || g->type == sym_TENSOR)
    write_fields (t, g);
  else if (g->type == sym_INT && g->global && !strcmp (g->name, "N"))
    text_add (t, "const int N = %d;\n", N);
  else if (g->type == sym_enumeration_constant)
    text_add (t, "const int %s = %d;\n", g->name, g->nd);
  else if (is_external_constant (g)) {
    text_add (t, "const %s %s%s = ", type_string (g), g->name,
	      g->reduct ? "_in_" : "");
    switch (g->type) {
    case sym_INT: text_add (t, "%d;\n", *((int *) g->pointer)); break;
    case sym_LONG: text_add (t, "%ld;\n", *((long *) g->pointer)); break;
    case sym_BOOL: text_add (t, "%d;\n", *((bool *) g->pointer)); break;
    case sym_FLOAT: text_add (t, "%.9g;\n", *((float *) g->pointer)); break;
    default: text_add (t, "%.17g;\n", *((double *) g->pointer));
    }
  }
}

static void write_attributes (Text * t, const External * externals)
{
  int n = 0;
  text_add (t, "struct _Attributes {\n");
  for (const External * g = externals; g; g = g->next)
    if (g->name[0] == '.') {
      text_add (t, "  %s %s", type_string (g), g->name + 1);
      for (int * d = g->data; d && *d > 0; d++)
	text_add (t, "[%d]", *d);
      text_add (t, ";\n"), n++;
    }
  text_add (t, "};\n");
  if (n == 0)
    return;
  int nfields = 0;
  for (scalar s in baseblock)
    if (s.gpu.index)
      nfields++;
  text_add (t, "const _Attributes _attr[%d] = {", nfields + 1);
  /* in the order of their numbers, which can be another one than that of the fields */
  for (int index = 1; index <= nfields; index++)
    for (scalar s in baseblock)
      if (s.gpu.index == index) {
        char * data = (char *) &_attribute[s.i];
        text_add (t, "{");
        for (const External * g = externals; g; g = g->next)
	  if (g->name[0] == '.') {
	    void * p = data + g->nd;
	    switch (g->type) {
	    case sym_INT: text_add (t, "%d", *((int *) p)); break;
	    case sym_BOOL: text_add (t, "%s", *((bool *) p) ? "true" : "false"); break;
	    case sym_FLOAT: text_add (t, "(float) %.9g", *((float *) p)); break;
	    case sym_DOUBLE: text_add (t, "(real) %.17g", *((double *) p)); break;
	    case sym_IVEC: {
	      ivec * v = p;
#if dimension == 2
	      text_add (t, "{%d,%d}", v->x, v->y);
#else
	      text_add (t, "{%d,%d,%d}", v->x, v->y, v->z);
#endif
	      break;
	    }
	    case sym_function_declaration: {
	      External * f = attribute_function (g, s);
	      text_add (t, "%d", f ? f->nd : 0);
	      break;
	    }
	    case sym_SCALAR: write_scalar (t, *((scalar *) p)); break;
	    case sym_VECTOR: write_vector (t, *((vector *) p)); break;
	    case sym_TENSOR: write_tensor (t, *((tensor *) p)); break;
	    default: text_add (t, "0");
	    }
	    text_add (t, ",");
	  }
        text_add (t, "},");
      }
  text_add (t, "{}};\n");
}

/**
## All the variables and functions used by a kernel

Its own list, and the lists of the functions it calls, and of those which these
ones call, etc. */

typedef struct { External * first, * last; } Externals;

static bool externals_add (Externals * e, External * g, const ForeachData * loop)
{
  if (g->type == sym_function_declaration || g->type == sym_function_definition) {
    bool is_attribute = g->name[0] == '.';
    for (scalar s in baseblock)
      if (!is_attribute || s.gpu.index) {
	void * p = is_attribute ?
	  *((void **)(((char *) &_attribute[s.i]) + g->nd)) : g->pointer;
	if (p) {
	  External * f = _get_function ((long) p);
	  if (!f) {
	    fprintf (stderr, "%s:%d: CUDA: error: unregistered function '%s'\n",
		     loop->fname, loop->line, g->name);
	    return false;
	  }
	  if (!f->used) {
	    f->used = true;
	    for (External * i = f->externals; i && i->name; i++)
	      if (!externals_add (e, i, loop))
		return false;
	    f->next = NULL;
	    if (e->last) e->last->next = f; else e->first = f;
	    e->last = f;
	  }
	}
	if (!is_attribute)
	  break;
      }
  }
  for (External * i = e->first; i; i = i->next)
    if (!strcmp (g->name, i->name) && g->global == i->global)
      return true;                                    /* already in the list */
  g->next = NULL;
  if (e->last) e->last->next = g; else e->first = g;
  e->last = g;
  return true;
}

/* Is this name in the text, as a whole word? */
static bool is_in_text (const char * name, const char * text)
{
  int n = strlen (name);
  for (const char * s = text; (s = strstr (s, name)); s += n)
    if ((s == text || !(isalnum (s[-1]) || s[-1] == '_')) &&
	!(isalnum (s[n]) || s[n] == '_'))
      return true;
  return false;
}

/* The arguments of the loop itself are also in the list, for example the side in
   foreach_boundary(): their type does not matter if the body does not use them */
static bool externals_check (const Externals * e, const ForeachData * loop,
			     const char * kernel)
{
  for (const External * g = e->first; g; g = g->next) {
    const char * error = NULL;
    if (g->type != sym_function_definition && !type_string (g) &&
	!is_in_text (g->name, kernel))
      continue;
    if (g->type != sym_function_definition && !type_string (g))
      error = "unknown type";
    else if (g->reduct && !strchr ("+mM", g->reduct))
      error = "unknown reduction";
    else if (g->reduct && (g->data || (g->type != sym_DOUBLE && g->type != sym_FLOAT &&
				       g->type != sym_INT && g->type != sym_LONG &&
				       g->type != sym_BOOL)))
      error = "reductions are only possible for numbers";
    else if (is_argument (g) && g->nd)
      error = "pointers are not possible";
    if (error) {
      fprintf (stderr, "%s:%d: CUDA: error: %s for '%s'\n",
	       loop->fname, loop->line, error, g->name);
      return false;
    }
  }
  return true;
}

static bool externals_merge (Externals * e, External * externals,
			     const ForeachData * loop, const char * kernel)
{
  static External ext[] = {
    { .name = "X0", .type = sym_DOUBLE, .pointer = &X0, .global = 1 },
    { .name = "Y0", .type = sym_DOUBLE, .pointer = &Y0, .global = 1 },
    { .name = "Z0", .type = sym_DOUBLE, .pointer = &Z0, .global = 1 },
    { .name = "L0", .type = sym_DOUBLE, .pointer = &L0, .global = 1 },
    { .name = "N",  .type = sym_INT,    .pointer = &N,  .global = 1 },
    { .name = NULL }
  };
  foreach_function (f, f->used = false);
  for (External * g = ext; g->name; g++)
    if (!externals_add (e, g, loop))
      return false;
  for (External * g = externals; g && g->name; g++)
    if (!externals_add (e, g, loop))
      return false;
  return externals_check (e, loop, kernel);
}

/**
## Which kernel?

The text of a kernel depends on the loop, and on the fields it is used for: their
numbers, their attributes, the number of constant fields. Kernels are found with a hash of
all this, made of 64 bits. */

typedef struct {
  void * kernel;
  uint64_t hash;
  int nconst;                         /* number of constant fields */
  External * arguments;               /* the global ones, copied: the list of  */
  int * local;                        /* a loop is gone when it returns. For   */
  int nglobal, nlocal;                /* the local ones, their number in it    */
  size_t size, localsize;
} CardKernel;

static CardKernel * _kernels = NULL;
static int _nkernels = 0;

static void free_kernel (CardKernel * k)
{
  for (int i = 0; i < k->nglobal; i++)
    sysfree (k->arguments[i].data);
  sysfree (k->arguments), sysfree (k->local);
}

static void free_kernels (void)
{
  for (int i = 0; i < _nkernels; i++)
    free_kernel (&_kernels[i]);
  sysfree (_kernels);
  _kernels = NULL, _nkernels = 0;
#if PRINTNKERNELS
  CardStats s = card_stats();
  fprintf (stderr, "# %ld kernels launched, %ld compiled, %ld from the cache, "
	   "%g MB to the card, %g MB back\n", s.launches, s.compiled, s.cached,
	   s.up/1e6, s.down/1e6);
#endif
}

static uint64_t hash_add (uint64_t h, const void * p, size_t n)
{
  const unsigned char * c = p;
  for (; n >= 8; n -= 8, c += 8) {
    uint64_t v;
    memcpy (&v, c, 8);
    h = (h ^ v)*0x9E3779B97F4A7C15ULL;
    h ^= h >> 32;
  }
  for (; n > 0; n--, c++)
    h = (h ^ *c)*1099511628211ULL;
  return h ^ (h >> 29);
}

static uint64_t hash_external (uint64_t h, const External * g)
{
  if (g->type == sym_function_declaration || g->type == sym_function_definition) {
    bool is_attribute = g->name[0] == '.';
    for (scalar s in baseblock)
      if (!is_attribute || s.gpu.index) {
	void * p = is_attribute ?
	  *((void **)(((char *) &_attribute[s.i]) + g->nd)) : g->pointer;
	h = hash_add (h, &p, sizeof (p));
	External * f = p ? _get_function ((long) p) : NULL;
	if (f && !f->used) {
	  f->used = true;
	  for (const External * e = f->externals; e && e->name; e++)
	    h = hash_external (h, e);
	}
	if (!is_attribute)
	  break;
      }
  }
  else if (g->name[0] == '.') {
    size_t size = 0;
    switch (g->type) {
    case sym_INT: size = sizeof (int); break;
    case sym_BOOL: size = sizeof (bool); break;
    case sym_FLOAT: size = sizeof (float); break;
    case sym_DOUBLE: size = sizeof (double); break;
    case sym_IVEC: size = sizeof (ivec); break;
    case sym_SCALAR: size = sizeof (scalar); break;
    case sym_VECTOR: size = sizeof (vector); break;
    case sym_TENSOR: size = sizeof (tensor); break;
    }
    for (scalar s in baseblock)
      if (s.gpu.index)
	h = hash_add (h, (char *) &_attribute[s.i] + g->nd, size);
  }
  else if (g->type == sym_SCALAR || g->type == sym_VECTOR || g->type == sym_TENSOR) {
    int n = list_size (g);
    h = hash_add (h, &n, sizeof (n));
    if (g->pointer)
      h = hash_add (h, g->pointer, n*(g->type == sym_SCALAR ? sizeof (scalar) :
				      g->type == sym_VECTOR ? sizeof (vector) :
				      sizeof (tensor)));
  }
  else if (is_external_constant (g))
    h = hash_add (h, g->pointer, external_size (g));
  return h;
}

static uint64_t hash_kernel (const External * externals, const char * kernel,
			     const LoopRegion * region)
{
  uint64_t h = 14695981039346656037ULL;
  int kind = region->sample ? 1 : region->side ? 2 : region->loop == TREE_VERTICES ? 3 : 0;
  h = hash_add (h, &kind, sizeof (kind));
  h = hash_add (h, &kernel, sizeof (kernel));      /* a text of the program */
  h = hash_add (h, &N, sizeof (N));
  h = hash_add (h, &nconst, sizeof (nconst));
  for (scalar s in baseblock)
    if (s.gpu.index) {
      int a[2] = { s.i, s.gpu.index };
      h = hash_add (h, a, sizeof (a));
    }
  foreach_function (f, f->used = false);
  for (const External * g = externals; g && g->name; g++)
    h = hash_external (h, g);
  return h;
}

/**
## Making a kernel */

/* qcc writes kernels for GLSL, where a cast is `real (x)`. It does the same for the
   pointers, which GLSL does not have:

       ((double *)&n)[0] = m.y;        in geometry.h
       (real *(&n))[0] = m.y;          written by qcc
       ((real *)(&n))[0] = m.y;        corrected here

   The name of a type, `*` and `(` are always such a cast. */
static void correct_casts (Text * t)
{
  static const char * types[] = {
    "real", "float", "double", "int", "long", "bool", "coord", "_coord",
    "scalar", "vector", "tensor", NULL
  };
  Text c = {0};
  const char * start = t->s;                 /* what is not copied yet */
  for (const char * p = t->s; *p; ) {
    if (!isalnum (*p) && *p != '_') {
      p++;
      continue;
    }
    const char * name = p;
    while (isalnum (*p) || *p == '_')
      p++;
    int n = p - name, i = 0;
    while (types[i] && (strlen (types[i]) != n || strncmp (types[i], name, n)))
      i++;
    if (!types[i])
      continue;
    const char * end = p, * q = p;           /* end: after the last `*` */
    while (*q == ' ' || *q == '*')
      if (*q++ == '*')
	end = q;
    if (end > p && *q == '(') {
      text_add (&c, "%.*s(%.*s)", (int) (name - start), start, (int) (end - name), name);
      start = p = end;
    }
  }
  if (c.s) {
    text_add (&c, "%s", start);
    text_free (t);
    *t = c;
  }
}

#if SINGLE_PRECISION
/* In single precision, qcc adds an `f` to the constants. A constant such as 1e-50, in
   geometry.h, is not a float, and 0 would be wrong: the code divides by it. Such a
   kernel calculates in double precision, as on the CPU. The fields and the arguments
   are still floats.

   Also with line_area(), in geometry.h: it divides by the components of the normal, and
   only takes them as 0 below 1e-10. With floats, a component of 1e-8 can be a rounding
   error, and the area is then wrong: 0 instead of 0.7.

   Returns true if the kernel must be in double, and then removes the `f` of all the
   constants */
static bool use_double (char * text)
{
  bool found = strstr (text, " line_area (") != NULL;
  for (int pass = 0; pass < 2; pass++) {
    char * out = text;
    for (char * p = text; *p; ) {
      if (isalpha (*p) || *p == '_') {                 /* a name */
	while (isalnum (*p) || *p == '_')
	  *out++ = *p++;
	continue;
      }
      if (!isdigit (*p) && !(*p == '.' && isdigit (p[1]))) {
	*out++ = *p++;
	continue;
      }
      char * end;
      double a = strtod (p, &end);
      bool suffix = *end == 'f' || *end == 'F';
      if (suffix && a != 0. && (fabs (a) < 1.2e-38 || fabs (a) > 3.4e38))
	found = true;
      while (p < end)
	*out++ = *p++;
      if (suffix) {
	if (pass == 0 || a == 1e30)       /* nodata is 1e30f, also in the fields */
	  *out++ = *p;
	p++;
      }
    }
    *out = '\0';
    if (!found)
      return false;
  }
  return true;
}
#endif

static bool make_kernel (CardKernel * k, const ForeachData * loop,
			 External * externals, const char * kernel,
			 const LoopRegion * region)
{
  const char * error = strstr (kernel, "@error ");
  if (error) {
    error += 7;
    fprintf (stderr, "%.*s\n", (int) strcspn (error, "\n"), error);
    return false;
  }
  Externals e = {NULL};
  if (!externals_merge (&e, externals, loop, kernel))
    return false;

  Text t = {0};
  for (const External * g = e.first; g; g = g->next)
    if (g->type == sym_enumeration_constant && !strcmp (g->name, "vertex"))
      text_add (&t, "#define TREE_VERTEX_FLAG 1\n");
  text_add (&t, "%s", kernel_preamble);
  k->nconst = max(nconst, 1);
  text_add (&t, "const int _nconst = %d;\n", k->nconst);
  write_attributes (&t, e.first);

  /**
  The arguments: the tree, the constant fields and the global variables, and then
  the local ones. The values of the constant fields are not in the text: for
  example diffusion() makes a new one at each timestep, and all its kernels would
  be compiled again. */

  text_add (&t, "struct _Ctx_ {\n  TreeKernel _k;\n  real _constant[%d];\n", k->nconst);
  k->size = sizeof (TreeKernel) + k->nconst*sizeof (real);
  for (External * g = e.first; g; g = g->next)
    if (g->global && is_argument (g)) {
      text_add (&t, is_sample (g, region) ? "  mutable " : "  ");
      write_declaration (&t, g);
      text_add (&t, ";\n");
      k->size = write_argument (NULL, k->size, g);
      k->arguments = sysrealloc (k->arguments, (k->nglobal + 1)*sizeof (External));
      External * copy = &k->arguments[k->nglobal++];
      *copy = *g, copy->next = copy->externals = NULL;
      if (g->data) {                                   /* its dimensions */
	int n = 0;
	while (((int *) g->data)[n] > 0)
	  n++;
	copy->data = sysmalloc ((n + 1)*sizeof (int));
	memcpy (copy->data, g->data, (n + 1)*sizeof (int));
      }
    }
  text_add (&t, "};\nstruct _Local {\n");
  if (region->sample) {
    text_add (&t, "  TreeRegion _region;\n");
    k->localsize = sizeof (TreeRegion);
  }
  if (region->side) {
    text_add (&t, "  int _side; mutable int level;\n");
    k->localsize = 2*sizeof (int);
  }
  for (External * g = e.first; g; g = g->next)
    if (!g->global && is_argument (g)) {
      text_add (&t, is_sample (g, region) ? "  mutable " : "  ");
      write_declaration (&t, g);
      text_add (&t, ";\n");
      k->localsize = write_argument (NULL, k->localsize, g);
      k->local = sysrealloc (k->local, (k->nlocal + 1)*sizeof (int));
      /* the values are not at the same place at each call: keep the number */
      int number = -1;
      for (External * i = externals; i && i->name; i++)
	if (i == g)
	  number = i - externals;
      if (number < 0) {
	fprintf (stderr, "%s:%d: CUDA: error: '%s' is not known\n",
		 loop->fname, loop->line, g->name);
	text_free (&t);
	return false;
      }
      k->local[k->nlocal++] = number;
    }
  if (!k->localsize)
    text_add (&t, "  int _unused;\n"), k->localsize = sizeof (int);
  text_add (&t, "};\n%s", kernel_functions);
#if SINGLE_PRECISION
  text_add (&t, "%s", kernel_double);
#endif
  if (k->size + k->localsize > 4000) {
    fprintf (stderr, "%s:%d: CUDA: error: too many arguments\n",
	     loop->fname, loop->line);
    text_free (&t);
    return false;
  }

  for (const External * g = e.first; g; g = g->next)
    if (!is_argument (g) && !g->reduct && (g->global || !is_normal_variable (g)))
      write_external (&t, g);

  /**
  The kernel itself. `continue` leaves the inner loop, which is done once. */

  char name[strlen (loop->func) + 20];
  snprintf (name, sizeof (name), "%s_%d", loop->func, loop->line);
  text_add (&t, "extern \"C\" __global__ void %s (const _Ctx_ _ctx0_, const _Local _local_)\n"
	    "{\n"
	    "const _Ctx_ * const _ctx_ = &_ctx0_;\n"
	    "const int _n_ = blockIdx.x*TREE_THREADS + threadIdx.x;\n", name);
  int nred = 0;
  for (const External * g = externals; g && g->name; g++)
    if (g->reduct) {
      if (g->reduct == '+')
	text_add (&t, "%s %s = 0;\n", type_string (g), g->name);
      else
	text_add (&t, "%s %s = %s(%s_in_);\n", type_string (g), g->name,
		  g->global ? "_GLOB_VAL_" : "_LOC_VAL_", g->name);
      nred++;
    }

  /**
  In foreach_region() the body is done for each point which is in the leaf. The
  position of the point is a variable of the program. It is the only argument which
  a kernel can change. */

  if (region->sample) {
    const External * p = NULL;
    for (const External * g = e.first; g && !p; g = g->next)
      if (is_sample (g, region))
	p = g;
    if (!p) {
      fprintf (stderr, "%s:%d: CUDA: error: the position is not a simple variable\n",
	       loop->fname, loop->line);
      text_free (&t);
      return false;
    }
    text_add (&t, "const TreeRegion * const _region_ = &_local_._region;\n"
	      "#define _sample_ %s(%s)\n",
	      p->global ? "_GLOB_VAL_" : "_LOC_VAL_", p->name);
  }

  text_add (&t, "if (_n_ < tree_range_size (&_ctx_->_k.range))\n"
	    "for (bool _once_ = true; _once_; _once_ = false) {\n"
	    "Point point;\n"
	    "point.axis = 0;\n"
	    "point.id = tree_range_id (_TREE_, &_ctx_->_k.range, _n_, &point.axis);\n");
  if (region->side)
    text_add (&t, "point.id = _boundary_leaf (_TREE_, point.id, _local_._side);\n"
	      "if (point.id < 0) continue;\n");
  if (region->loop == TREE_VERTICES)              /* all the cells: see loop_on_card() */
    text_add (&t, "point.id = _n_;\n"
	      "if (!_tree_vertex (_TREE_, point.id, false)) continue;\n"
	      "const int ig = -1, jg = -1, kg = -1;\n");
  text_add (&t, "point.level = tree_level (_TREE_, point.id);\n"
	    "point.i = tree_x (_TREE_, point.id, 0);\n"
	    "point.j = tree_x (_TREE_, point.id, 1);\n"
#if dimension == 3
	    "point.k = tree_x (_TREE_, point.id, 2);\n"
#endif
	    );
  for (const External * g = e.first; g; g = g->next)
    if (!is_argument (g) && !g->reduct && !g->global && is_normal_variable (g))
      write_external (&t, g);
  if (region->sample)
    text_add (&t, "int _cell[3], _first[3], _last[3];\n"
	      "bool _any = true;\n"
	      "for (int _d = 0; _d < dimension && _any; _d++) {\n"
	      "_cell[_d] = tree_x (_TREE_, point.id, _d) - GHOSTS;\n"
	      "_any = _region_points (_region_, _d, _cell[_d], point.level,"
	      " &_first[_d], &_last[_d]);\n}\n"
#if dimension == 2
	      "_first[2] = 0, _last[2] = _region_->n[2] - 1;\n"
	      "#define _inside_(d,x) ((d) == 2 || "
#else
	      "#define _inside_(d,x) ("
#endif
	      "_region_inside (_region_, d, x, _cell[d], point.level))\n"
	      "if (_any)\n"
	      "for (int _i = _first[0]; _i <= _last[0]; _i++) {\n"
	      "double _px = _region_position (_region_, 0, _i);\n"
	      "if (_inside_(0,_px))\n"
	      "for (int _j = _first[1]; _j <= _last[1]; _j++) {\n"
	      "double _py = _region_position (_region_, 1, _j);\n"
	      "if (_inside_(1,_py))\n"
	      "for (int _k = _first[2]; _k <= _last[2]; _k++) {\n"
	      "double _pz = _region_position (_region_, 2, _k);\n"
	      "if (_inside_(2,_pz)) {\n"
	      "_sample_.x = _px, _sample_.y = _py, _sample_.z = _pz;\n"
	      "%s\n}}}}\n}\n", kernel);
  else if (region->side)

    /**
    In foreach_boundary() the direction of the ghost cell is ig, jg, kg, and the
    position is the centre of the face. qcc does not write these definitions, because
    they are in the loop itself on the CPU. For it, `level` is an unknown variable of
    the program: _LOC_VAL_(level). */

    text_add (&t, "const int _out = _local_._side & 1 ? -1 : 1, _axis = _local_._side/2;\n"
	      "const int ig = _axis == 0 ? _out : 0, jg = _axis == 1 ? _out : 0,"
	      " kg = _axis == 2 ? _out : 0;\n"
	      "const int level = point.level;\n"
	      "_local_.level = level;\n"
	      "const real Delta = _GLOB_VAL_(L0)/(1 << level), Delta_x = Delta,"
	      " Delta_y = Delta;\n"
	      "const real x = ((ig + 1)/real(2) + (point.i - GHOSTS))*Delta + _GLOB_VAL_(X0);\n"
	      "const real y = ((jg + 1)/real(2) + (point.j - GHOSTS))*Delta + _GLOB_VAL_(Y0);\n"
#if dimension == 3
	      "const real Delta_z = Delta;\n"
	      "const real z = ((kg + 1)/real(2) + (point.k - GHOSTS))*Delta + _GLOB_VAL_(Z0);\n"
#endif
	      "{\n%s\n}\n}\n", kernel);
  else
    text_add (&t, "%s\n}\n", kernel);
  nred = 0;
  for (const External * g = externals; g && g->name; g++)
    if (g->reduct)
      text_add (&t, "_tree_reduce<'%c'> (%s, &_ctx_->_k, %d);\n",
		g->reduct, g->name, nred++);
  text_add (&t, "}\n");

  correct_casts (&t);
#if PRINTKERNEL
  fprintf (stderr, "========= %s:%d\n%s=========\n", loop->fname, loop->line, t.s);
#endif
#if SINGLE_PRECISION
  if (use_double (t.s)) {
    Text d = {0};
    text_add (&d, "#define TREE_DOUBLE 1\n%s", t.s);
    text_free (&t);
    t = d;
  }
#endif
  k->kernel = card_compile (t.s, name);
#if PRINTKERNELERROR
  if (!k->kernel)
    fprintf (stderr, "========= %s:%d\n%s=========\n", loop->fname, loop->line, t.s);
#endif
  text_free (&t);
  return k->kernel != NULL;
}

/* The kernel for this loop, or NULL if it cannot be done. */
static CardKernel * find_kernel (ForeachData * loop, External * externals,
				 const char * kernel, const LoopRegion * region)
{
  uint64_t hash = hash_kernel (externals, kernel, region);
  for (int i = 0; i < _nkernels; i++)
    if (_kernels[i].hash == hash)
      return _kernels[i].kernel ? &_kernels[i] : NULL;
  CardKernel k = { .hash = hash };
  make_kernel (&k, loop, externals, kernel, region);
  _kernels = sysrealloc (_kernels, (_nkernels + 1)*sizeof (CardKernel));
  _kernels[_nkernels++] = k;                /* also if there was an error */
  return k.kernel ? &_kernels[_nkernels - 1] : NULL;
}

/**
## Running a loop */

static bool is_field_of_loop (const External * g, scalar s)
{
  int n = g->pointer ? list_size (g) : 0;
  if (g->type == sym_VECTOR)
    n *= dimension;
  else if (g->type == sym_TENSOR)
    n *= dimension*dimension;
  else if (g->type != sym_SCALAR)
    return false;
  for (int i = 0; i < n; i++)
    if (((scalar *) g->pointer)[i].i == s.i)
      return true;
  return false;
}

/* Copies the fields to the side which does the loop. The stencils do not see a field
   which is only read through a pointer to a function: for example h, in position() of
   curvature.h. So this also does all the fields which the loop knows. */
static void sync_loop (const ForeachData * loop, const External * externals,
		       SyncMode mode)
{
  for (scalar s in baseblock)
    if (!(s.stencil.io & (s_input|s_output)) &&
	(mode == GPU_WRITE ? s.gpu.stored > 0 : s.gpu.stored < 0))
      for (const External * g = externals; g && g->name; g++)
	if (g->name[0] != '.' && is_field_of_loop (g, s)) {
	  if (mode == GPU_WRITE)
	    field_to_card (s);
	  else
	    field_to_cpu (s);
	  s.gpu.stored = 0;
	  break;
	}
  gpu_cpu_sync (baseblock, mode, loop->fname, loop->line);
}

/* The fields which are read or written, then those of which the kernel only uses an
   attribute. For example c, in heights(): c.prolongation (point, s.x) */
static void number_fields (const External * externals)
{
  for (scalar s in baseblock)
    s.gpu.index = 0;
  int index = 1;
  for (scalar s in baseblock)
    if ((s.stencil.io & (s_input|s_output)) && !s.gpu.index) {
      if (s.v.x.i < 0)
	s.gpu.index = index++;
      else {                                   /* the other components too */
	vector v = s.v;
	for (scalar c in {v})
	  if (!c.gpu.index)
	    c.gpu.index = index++;
      }
    }
  bool attributes = false;
  for (const External * g = externals; g && g->name; g++)
    if (g->name[0] == '.')
      attributes = true;
  if (attributes)
    for (const External * g = externals; g && g->name; g++)
      if (g->name[0] != '.' && (g->type == sym_SCALAR || g->type == sym_VECTOR ||
				g->type == sym_TENSOR))
	for (scalar s in baseblock)
	  if (!s.gpu.index && is_field_of_loop (g, s))
	    s.gpu.index = index++;
}

typedef enum { NOT_POSSIBLE, DONE, NOTHING_TO_DO } LoopResult;

static LoopResult loop_on_card (ForeachData * loop, const LoopRegion * region,
				External * externals, const char * kernel)
{
  tree_to_card();
  TreeRange range = {{0}};
  if (region->loop == TREE_POINT) {
    Point point = locate (region->p.x, region->p.y, region->p.z);
    if (point.level >= 0)
      range.id = _AT(point,0,0,0), range.n[0] = 1;
  }
  else if (region->side) {                        /* the ghost cells, all levels */
    const HyperEdges * a = &card_links()->edges[TREE_BOUNDARY];
    range.list[0] = a->target, range.n[0] = a->n;
  }
  else if (region->loop == TREE_VERTICES)        /* all the cells, not a list */
    range.n[0] = card_links()->n;
  else if (region->loop == TREE_REFINED || region->loop == TREE_TO_COARSEN)
    range = card_adapted (region->loop, region->level, true);
  else
    range = tree_range (card_links(), region->loop, region->level);
  if (region->loop == TREE_FACES)
    for (int d = 0; d < dimension; d++)
      if (!(loop->face & (1 << d)))
	range.n[d] = 0;
  if (tree_range_size (&range) == 0)
    return NOTHING_TO_DO;

  /**
  The boundary conditions can use other fields: we need to know which. */

  if (region->loop == TREE_GHOSTS)
    for (scalar s in baseblock)
      if (s.stencil.io & s_output) {
	scalar * list = NULL;
	if (s.v.x.i < 0)
	  list = list_append (list, s);
	else {
	  vector v = s.v;
	  for (scalar c in {v})
	    list = list_append (list, c);
	}
	for (scalar c in list)
	  for (int b = 0; b < 2*dimension; b++)
	    if (c.boundary_stencil[b])
	      c.boundary_stencil[b] ((Point){0}, (Point){0}, c, NULL);
	free (list);
	s.stencil.io |= s_output;
      }

  number_fields (externals);
  CardKernel * k = find_kernel (loop, externals, kernel, region);
  if (!k)
    return NOT_POSSIBLE;

  sync_loop (loop, externals, GPU_WRITE);

  char ctx[k->size + 16], local[k->localsize + 16];
  memset (ctx, 0, k->size + 16);
  memset (local, 0, k->localsize + 16);
  TreeKernel * t = (TreeKernel *) ctx;
  t->range = range;
  for (const External * g = externals; g && g->name; g++)
    if (g->reduct)
      t->nreductions++;

  size_t n = sizeof (TreeKernel);
  for (int i = 0; i < k->nconst; i++, n += sizeof (real))
    *((real *) (ctx + n)) = i < nconst ? _constant[i] : 0.;
  for (int i = 0; i < k->nglobal; i++)
    n = write_argument (ctx, n, &k->arguments[i]);
  n = 0;
  if (region->sample) {
    TreeRegion r = {
      .start  = { region->box[0].x, region->box[0].y, region->box[0].z },
      .width  = { region->box[1].x - region->box[0].x,
		  region->box[1].y - region->box[0].y,
		  region->box[1].z - region->box[0].z },
      .origin = { X0, Y0, Z0 }, .L0 = L0,
      .n = { region->n.x, region->n.y, region->n.z }
    };
    tree_region_init (&r);
    memcpy (local, &r, sizeof (r));
    n = sizeof (r);
  }
  if (region->side) {
    int side[2] = { region->side - 1 };
    memcpy (local, side, sizeof (side));
    n = sizeof (side);
  }
  for (int i = 0; i < k->nlocal; i++)
    n = write_argument (local, n, &externals[k->local[i]]);
  card_run (k->kernel, t, (void *[]){ ctx, local });

  int i = 0;
  for (const External * g = externals; g && g->name; g++)
    if (g->reduct) {
#define _CARD_REDUCED(type) *((type *) g->pointer) =				\
	card_reduction (i, g->reduct, *((type *) g->pointer))
      switch (g->type) {
      case sym_DOUBLE: _CARD_REDUCED (double); break;
      case sym_FLOAT: _CARD_REDUCED (float); break;
      case sym_INT: _CARD_REDUCED (int); break;
      case sym_LONG: _CARD_REDUCED (long); break;
      case sym_BOOL: _CARD_REDUCED (bool); break;
      }
#undef _CARD_REDUCED
      i++;
    }

  /**
  On periodic axes, the copies of the root follow it. */

  if (_tree->periodic && (region->level == 0 || grid->depth == 0)) {
    int nvar = datasize/sizeof(real), list[nvar], m = 0;
    for (scalar s in baseblock)
      if (s.stencil.io & s_output)
	for (int b = 0; b < max(s.block, 1); b++)
	  list[m++] = s.i + b;
    if (m > 0)
      card_copies (list, m);
  }
  return DONE;
}

bool tree_end_stencil (ForeachData * loop, const LoopRegion * region,
		       External * externals, const char * kernel)
{
  bool leaves = !_level_loop;

  /**
  Loops on the leaves: automatic boundary conditions, as in stencils.h. They are
  done by other loops, on the card, so we must not lose the stencils of this
  one. */

  if (leaves) {
    int first = loop->first;
    if (region->loop == TREE_POINT)
      loop->first = 0;                              /* to avoid warnings */
    check_stencil (loop);
    loop->first = first;
    int nvar = datasize/sizeof(real), io[nvar + 1], width[nvar + 1];
    for (scalar s in baseblock)
      io[s.i] = s.stencil.io, width[s.i] = s.stencil.width;
    boundary_stencil (loop);
    for (scalar s in baseblock)
      s.stencil.io = io[s.i], s.stencil.width = width[s.i];
  }

  bool on_card = false;
  if (_card_ready && ((loop->parallel == 1 && !on_cpu) || loop->parallel == 3)) {
    LoopResult result = loop_on_card (loop, region, externals, kernel);
    if (result == NOTHING_TO_DO)
      return loop->parallel != 3;              /* no field has changed */
    on_card = result == DONE;
    if (!on_card) {
      if (loop->first || loop->parallel == 3)
	fprintf (stderr, "%s:%d: %s: foreach() done on CPU (see CUDA errors above)\n",
		 loop->fname, loop->line, loop->parallel == 3 ? "error" : "warning");
      if (loop->parallel == 3)
	exit (1);
    }
  }
  if (!on_card && _card_ready)
    sync_loop (loop, externals, GPU_READ);

  for (scalar s in baseblock)
    if (s.stencil.io & s_output)
      s.gpu.stored = on_card ? -1 : 1;
  loop->face = 0;
  return on_card && loop->parallel != 3;
}
