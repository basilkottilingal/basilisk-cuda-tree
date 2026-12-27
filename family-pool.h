#ifndef _FAMILY_POOL_H_
#define _FAMILY_POOL_H_

  /**
  # A pool of ids, and the arrays which are indexed by them

  Gives ids to families of 2^dimension siblings:

      id = nroot + (family << dimension) + c          (0 <= c < 2^dimension)

  where the first nroot ids are for the cells of level 0.

  An id never changes, but the arrays move when the pool grows. So keep ids,
  not addresses: this is the opposite of pool.h, whose objects never move.

      FamilyPool * p = family_pool_new (nroot, 0);
      Real * a = NULL;
      int * parent = NULL;
      family_attach_cells (p, a);        // one value for each cell
      family_attach (p, parent);         // one value for each family

      int f = family_alloc (p);          // may double a and parent
      a [family_first (p, f)] = 1.;

  The pool writes the new address in the variable itself, a or parent. The
  variable must thus stay where it is (not in a struct which moves) until it
  is detached, and any copy of the address is lost when the pool grows.

  Values are not set to zero: neither at first, nor when a family is reused.

  Not thread safe. */

  #include <stddef.h>
  #include "tree-cuda-common.h"

  /* number of families of a new pool, if not given */
  #ifndef FAMILY_POOL_MIN
  #  define FAMILY_POOL_MIN 4096
  #endif

  typedef struct _FamilyPool FamilyPool;

  #ifdef __cplusplus
  extern "C" {
  #endif

  FamilyPool * family_pool_new     (int nroot, int max); /* 0: the default */
  void         family_pool_destroy (FamilyPool * p);     /* and the arrays */

  /* The lowest free family, or a new one at the end if there is none. */
  int  family_alloc   (FamilyPool * p);

  /* A family which is freed is not given again before family_commit(), so
     that the lists and the card can use the old mesh until then. */
  void family_free    (FamilyPool * p, int family);

  /* What changed since the last family_commit(), in increasing order: the
     families which are new, and those which are gone. A family which came and
     went in between is in neither. They return the number of families; list
     can be NULL, to get only this number. */
  int  family_added   (const FamilyPool * p, int * list);
  int  family_removed (const FamilyPool * p, int * list);

  /* The changes are done: the families which were freed can be given again,
     and the two lists above are empty. */
  void family_commit  (FamilyPool * p);

  /* Room for at least max families. family_alloc() calls it when the pool is
     full, to double it. All the arrays grow, and keep their values. */
  void family_reserve (FamilyPool * p, int max);

  /* Gives new numbers to all the families, without holes: family order [f]
     becomes family f, for 0 <= f < family_used(). The values of all the arrays
     move with them. The ids which are stored in the arrays are not changed:
     this is for the caller. There must be no change since family_commit(). */
  void family_renumber (FamilyPool * p, const int * order);

  int  family_first   (const FamilyPool * p, int family); /* id of child 0 */
  int  family_used    (const FamilyPool * p); /* given and not freed */
  int  family_end     (const FamilyPool * p); /* all are below this one */
  int  family_max     (const FamilyPool * p); /* allocated */
  int  family_ids     (const FamilyPool * p); /* all ids are below this one */
  int  family_is_used (const FamilyPool * p, int family);

  /* Use the macros below */
  void family_attach_array (FamilyPool * p, void * address, size_t size,
                            int cells);
  void family_detach_array (FamilyPool * p, void * address);

  #ifdef __cplusplus
  }
  #endif

  /* The pool allocates the array a, then keeps it large enough. It must be
     NULL before. Detaching frees it, and sets it back to NULL. */
  #define family_attach_cells(p, a)                                     \
    family_attach_array (p, &(a), sizeof (*(a)), 1)
  #define family_attach(p, a)                                           \
    family_attach_array (p, &(a), sizeof (*(a)), 0)
  #define family_detach(p, a)                                           \
    family_detach_array (p, &(a))

#endif
