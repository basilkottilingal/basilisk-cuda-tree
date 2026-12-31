# Compiles a Basilisk program with our own tree: the same as compile.sh.
# From the folder of the program, for ring.c:
#
#   make -f /path/to/basilisk-cuda-tree/Makefile ring GRID=cuda/octree
#
# BASILISK must be the folder src/ of Basilisk, as its INSTALL file asks for:
#
#   export BASILISK=/path/to/basilisk/src
#
#   GRID=cuda/octree, cuda/quadtree                  graphics card, single precision
#   GRID=cuda/double/octree, cuda/double/quadtree    graphics card, double precision
#   GRID=cpu/octree, cpu/quadtree                    our tree without the card
#   FLAGS="-DPRINTNKERNELS=1 ..."                    other options for qcc
#   LIBS="-lfoo ..."                                 other libraries, or .o files
#
#   make -f ... lib GRID=...     only the library of this grid
#   make -f ... libs             the libraries of all the grids
#   make -f ... clean            removes the libraries
#
# The libraries are kept in lib/ (or in $TREE_LIB), one for each grid. The name says
# which, e.g. liboctree-cuda-float.a for cuda/octree. They are made again when a source
# file has changed. compile.sh also gets them from here. Two choices, after a "clean"
# if the library exists:
#
#   CUDA_ARCH=sm_80     another generation of cards. Default: sm_86
#   BGHOSTS=1           only one layer of ghost cells gets values. Default: GHOSTS (2).
#                       Not if the program needs two, e.g. with heights.h or embed.h

# Without files it does nothing, but the wiki of Basilisk then sees that this is a Makefile
.PRECIOUS:

GRID      ?= cuda/octree
HERE      := $(patsubst %/,%,$(dir $(realpath $(lastword $(MAKEFILE_LIST)))))
CUDA_ARCH ?= sm_86
TREE_LIB  ?= $(HERE)/lib

GRIDS := cuda/octree cuda/quadtree               \
         cuda/double/octree cuda/double/quadtree \
	 cpu/octree cpu/quadtree
ifeq ($(filter $(GRID),$(GRIDS)),)
  $(error GRID=$(GRID) is not one of: $(GRIDS))
endif

# Only the programs need Basilisk, not the libraries
ifneq ($(filter-out help lib libs link clean,$(MAKECMDGOALS)),)
  ifeq ($(wildcard $(BASILISK)/qcc),)
    $(warning qcc was not found in BASILISK='$(BASILISK)')
    $(error Set it first: export BASILISK=/path/to/basilisk/src)
  endif
  override BASILISK := $(realpath $(BASILISK))
  export BASILISK
endif

# What the name of the grid says
DIM   := $(if $(findstring quadtree,$(GRID)),2,3)
CARD  := $(filter cuda/%,$(GRID))
FLOAT := $(if $(CARD),$(if $(findstring double,$(GRID)),,1))
NAME  := $(notdir $(GRID))-$(if $(CARD),cuda,cpu)-$(if $(FLOAT),float,double)
LIB   := $(abspath $(TREE_LIB))/lib$(NAME).a
OBJ   := $(abspath $(TREE_LIB))/objects/$(NAME)

LAYERS := $(if $(BGHOSTS),-DBGHOSTS=$(BGHOSTS))
DEFS   := $(if $(FLOAT),-DSINGLE_PRECISION) $(LAYERS) -Ddimension=$(DIM)

OBJECTS := $(addprefix $(OBJ)/,tree.o family-pool.o nano-vdb.o)
ifneq ($(CARD),)
  NVCC := $(realpath $(shell which nvcc))
  ifeq ($(NVCC),)
    $(error nvcc was not found)
  endif
  CUDALIB := $(patsubst %/bin/nvcc,%/lib64,$(NVCC))
  OBJECTS += $(OBJ)/card.o $(OBJ)/headers.o
  CUDALIBS := -L$(CUDALIB) -Wl,-rpath,$(CUDALIB) -lnvrtc -lcudart_static -lcuda \
	-lstdc++ -ldl -lrt -lpthread
endif

# Any source file makes the whole library again, and this file too: it has the flags
SOURCES := $(wildcard $(addprefix $(HERE)/,*.h *.c *.cu)) $(HERE)/Makefile

.SUFFIXES:
MAKEFLAGS += -r
.PHONY: help lib libs link clean FORCE
help:
	@sed -n '2,/^$$/s/^# \{0,1\}//p' $(HERE)/Makefile

# The program is always compiled: make does not know the headers of Basilisk which it
# uses, nor if GRID or FLAGS are those of the last time. qcc only works from the
# folder of the program. The library is after LIBS, which may need it
%: %.c $(LIB) FORCE
	cd $(dir $<) && $(BASILISK)/qcc -O2 -disable-dimensions $(LAYERS) $(FLAGS) -I$(HERE) \
	  -grid=$(GRID) $(notdir $<) -o $(abspath $@) $(LIBS) $(LIB) $(CUDALIBS) -lm

lib: $(LIB)
	@:

# For compile.sh: what a program must be linked with
link: $(LIB)
	@echo $(LIB) $(CUDALIBS)

libs:
	@for g in $(GRIDS); do \
	  $(MAKE) --no-print-directory -f $(HERE)/Makefile lib GRID=$$g || exit 1; done

# Files are written under another name first: a program never links half a library.
# A new archive each time: ar would keep the objects which are not used any more
$(LIB): $(OBJECTS)
	rm -f $@.$$$$ && ar rcs $@.$$$$ $^ && mv $@.$$$$ $@

make-object = @mkdir -p $(OBJ) && echo '*' > $(TREE_LIB)/.gitignore; \
	set -x; $(1) -o $@.$$$$ && mv $@.$$$$ $@ || { rm -f $@.$$$$; exit 1; }

$(OBJ)/headers.o: $(HERE)/tree-card-headers.c $(SOURCES)
	$(call make-object,cd $(HERE) && gcc -c tree-card-headers.c)

$(OBJ)/card.o: $(HERE)/tree-card.cu $(SOURCES)
	$(call make-object,$(NVCC) -arch=$(CUDA_ARCH) -O2 $(DEFS) -c $<)

$(OBJ)/%.o: $(HERE)/%.c $(SOURCES)
	$(call make-object,gcc -std=c99 -O2 $(DEFS) -c $<)

clean:
	rm -f $(TREE_LIB)/lib*tree-c*.a $(TREE_LIB)/objects/*/*.o

# The rule of the programs must never try to make a source file
$(sort $(SOURCES) $(MAKEFILE_LIST)): ;
FORCE:
