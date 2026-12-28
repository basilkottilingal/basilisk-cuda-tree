/* The text of the headers which are used by the kernels, copied in the program
   by the assembler: they are then always those the driver was compiled with */

#define TEXT(name, file)                                                     \
  __asm__ (".section .rodata\n.global " #name "\n" #name ":\n"                \
           ".incbin \"" file "\"\n.byte 0\n.previous\n")

TEXT (tree_kernel_text, "tree-kernel.h");
TEXT (tree_range_text,  "tree-range.h");
TEXT (tree_links_text,  "tree-links.h");
TEXT (tree_common_text, "tree-cuda-common.h");
TEXT (nano_vdb_text,    "nano-vdb.h");
