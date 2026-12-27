/**
# Our tree, for the programs which use Basilisk's tree

The two trees cannot be included in the same file. */

#include "tree-links.h"

void *            our_new     (int level, int periodic);
/* the same mesh as in links made by tree-fields.h */
void *            our_like    (const TreeLinks * h, int periodic);
void              our_free    (void * t);
const TreeLinks * our_links   (const void * t);
const uint8_t *   our_nrefined (const void * t);
int               our_get     (const void * t, int l, const int * x);
int               our_refine  (void * t, int id);
int               our_coarsen (void * t, int id);
int               our_next    (const void * t, int id); /* -1: the first one */
void              our_update  (void * t);
void              our_relist  (void * t); /* even if nothing has changed */
void              our_commit  (void * t);
long              our_check   (const void * t);
void              our_order   (void * t);   /* tree_renumber() */
int               our_scalar  (void * t);
Real *            our_data    (const void * t, int s);
void              our_boundary (void * t, int s, const TreeBC * bc, double L0);
void              our_changes (const void * t, int * added, int * removed);
size_t            our_lookup_memory (const void * t);
long              our_iterators (void * t);
