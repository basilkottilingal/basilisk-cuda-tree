/**
# Our adapt_wavelet(), for the programs written in Basilisk C

It has the same name as Basilisk's, so it is called through test-adapt.cu. */

#ifdef __cplusplus
extern "C" {
#endif

/* the tree is also the one of test-tree.h. The fields are numbered from 0 */
void * our_card      (void * our, int nfield, double L0);
void   our_card_free (void * card);
void   our_bc        (void * card, int field, const TreeBC * bc);
void   our_set       (void * card, int field, const Real * values);
void   our_get_field (void * card, int field, Real * values);

/* The first nslist fields decide, all are updated. n [0]: refined,
   n [1]: coarsened. ms: the 6 steps of AdaptTimes, or NULL */
void   our_adapt     (void * card, int nslist, const double * max,
                      int maxlevel, int minlevel, int * n, double * ms);

int    our_links_differ (void * card); /* 0 if the card has the last links.
                                          Rebuilds the lists of the CPU */
int    our_random_changes (void * card, int n, int maxlevel);

/* 0 if the values of all the cells are still the same after it */
int    our_renumber  (void * card);

/* for bench-adapt.c */
void   our_front     (void * card, int field, double x0, double radius,
                      double width);
double our_laplacian_time (void * card);                   /* in ms */
double our_used      (const void * our);  /* families in use / highest one */

#ifdef __cplusplus
}
#endif
