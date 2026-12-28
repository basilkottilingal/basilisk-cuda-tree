#ifndef _TREE_CARD_H_
#define _TREE_CARD_H_

  /**
  # The driver: what a program compiled by qcc asks to the card

  The tree on the card, the fields, and the kernels made by qcc, compiled when
  the program runs. */

  #include "tree.h"
  #include "tree-kernel.h"

  #ifdef __cplusplus
  extern "C" {
  #endif

  /* The tree. To be called when the mesh has changed. The first time it is
     copied, and then only the changes. Calls tree_commit() */
  void   card_mesh        (Tree * t);
  void   card_free_mesh   (void);
  const  TreeLinks * card_links (void);

  /* The fields: n scalars with size values. They keep their values */
  void   card_fields      (int n, size_t size);
  void   card_upload      (int s, const Real * from, int n);
  void   card_download    (Real * to, int s, int n);
  void   card_fill        (int s, double value);
  /* Periodic axes: the copies of the root get its values */
  void   card_copies      (const int * s, int n);

  /* The kernels. NULL if there is an error, which is written in stderr.
     They are kept in $TMPDIR/tree-kernels-<user>, for the next time */
  void * card_compile     (const char * source, const char * name);

  /* Runs a kernel on k->range. k: the first member of the arguments, which are
     nargs structures. data, size, links and reduced are filled here */
  void   card_run         (void * kernel, TreeKernel * k, void ** args);
  /* reduction number i of the last kernel. op: '+', 'm' (min) or 'M' */
  double card_reduction   (int i, char op, double value);
  void   card_wait        (void);

  /* since the start: number of kernels launched, compiled, bytes copied */
  typedef struct { long launches, compiled, cached, up, down; } CardStats;
  CardStats card_stats    (void);

  #ifdef __cplusplus
  }
  #endif

#endif
