# Compiles a Basilisk program with our own tree: the same as compile.sh.
# From the folder of the program, for ring.c:
#
#   make -f .../gpu-tree/cuda/Makefile ring GRID=cuda/octree
#
#   GRID=cuda/octree, cuda/quadtree                  graphics card, single precision
#   GRID=cuda/double/octree, cuda/double/quadtree    graphics card, double precision
#   GRID=cpu/octree, cpu/quadtree                    our tree without the card
#   FLAGS="-DPRINTNKERNELS=1 ..."                    other options for qcc
#   LIBS="-lfoo ..."                                 other libraries, or .o files
#
#   make -f ... lib GRID=...     only the library of this grid
#   make -f ... libs             the libraries of all the grids
#   make -f ... clean            removes the objects of the libraries
#
# The libraries are kept in lib/ (or in $TREE_LIB), as with compile.sh. They are made
# again when a source file has changed. CUDA_ARCH: default sm_86.

GRID ?= cuda/octree
HERE := $(patsubst %/,%,$(dir $(realpath $(lastword $(MAKEFILE_LIST)))))
BASILISK ?= $(realpath $(HERE)/../../src)
export BASILISK
CUDA_ARCH ?= sm_86
TREE_LIB ?= $(HERE)/lib

GRIDS := cuda/octree cuda/quadtree cuda/double/octree cuda/double/quadtree \
	cpu/octree cpu/quadtree
ifeq ($(filter $(GRID),$(GRIDS)),)
  $(error GRID=$(GRID) is not one of: $(GRIDS))
endif

# What the name of the grid says
DIM := $(if $(findstring quadtree,$(GRID)),2,3)
CARD := $(filter cuda/%,$(GRID))
FLOAT := $(if $(CARD),$(if $(findstring double,$(GRID)),,1))
LIB := $(TREE_LIB)/$(DIM)-$(if $(FLOAT),float,double)

# heights.h and embed.h ask for two layers of ghost cells: the libraries have both,
# and the program only fills those it needs (BGHOSTS)
DEFS := $(if $(FLOAT),-DSINGLE_PRECISION) -DBGHOSTS=2 -Ddimension=$(DIM)

OBJECTS := $(addprefix $(LIB)/,tree.o family-pool.o nano-vdb.o)
ifneq ($(CARD),)
  NVCC := $(realpath $(shell which nvcc))
  ifeq ($(NVCC),)
    $(error nvcc was not found)
  endif
  CUDALIB := $(patsubst %/bin/nvcc,%/lib64,$(NVCC))
  OBJECTS += $(LIB)/card.o $(LIB)/headers.o
  CUDALIBS := -L$(CUDALIB) -Wl,-rpath,$(CUDALIB) -lnvrtc -lcudart_static -lcuda \
	-lstdc++ -ldl -lrt -lpthread
endif

# As in compile.sh, any source file makes the whole library again
SOURCES := $(wildcard $(addprefix $(HERE)/,*.h *.c *.cu *.cuh))

.SUFFIXES:
MAKEFLAGS += -r
.PHONY: help lib libs clean FORCE
help:
	@sed -n '2,18s/^# \{0,1\}//p' $(HERE)/Makefile

# The program is always compiled: make does not know the headers of Basilisk which it
# uses, nor if GRID or FLAGS are those of the last time. qcc only works from the
# folder of the program
%: %.c $(OBJECTS) FORCE
	cd $(dir $<) && $(BASILISK)/qcc -O2 -disable-dimensions $(FLAGS) -I$(HERE) \
	  -grid=$(GRID) $(notdir $<) $(OBJECTS) -o $(abspath $@) \
	  $(LIBS) $(CUDALIBS) -lm

lib: $(OBJECTS)
	@:

libs:
	@for g in $(GRIDS); do \
	  $(MAKE) --no-print-directory -f $(HERE)/Makefile lib GRID=$$g || exit 1; done

# Written under another name first: a program never links half a file
make-object = @mkdir -p $(LIB) && echo '*' > $(TREE_LIB)/.gitignore; \
	set -x; $(1) -o $@.$$$$ && mv $@.$$$$ $@ || { rm -f $@.$$$$; exit 1; }

$(LIB)/headers.o: $(HERE)/tree-card-headers.c $(SOURCES)
	$(call make-object,cd $(HERE) && gcc -c tree-card-headers.c)

$(LIB)/card.o: $(HERE)/tree-card.cu $(SOURCES)
	$(call make-object,$(NVCC) -arch=$(CUDA_ARCH) -O2 $(DEFS) -c $<)

$(LIB)/%.o: $(HERE)/%.c $(SOURCES)
	$(call make-object,gcc -std=c99 -O2 $(DEFS) -c $<)

clean:
	rm -f $(foreach d,2-float 2-double 3-float 3-double,$(TREE_LIB)/$(d)/*.o)

# The rule of the programs must never try to make a source file
$(sort $(SOURCES) $(MAKEFILE_LIST)): ;
FORCE:
