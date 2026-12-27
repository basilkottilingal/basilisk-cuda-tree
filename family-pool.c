#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include "family-pool.h"

enum { FREE, USED, PENDING };

typedef struct {
  void * address;       /* of the variable which holds the array */
  size_t size;          /* of one value */
  int cells;            /* one value for each cell, or for each family */
} Attached;

struct _FamilyPool {
  int nroot;
  int end, max;         /* families given at least once, allocated */
  int used;
  int * next;           /* list of the free and pending families */
  unsigned char * state;
  int free, pending;    /* first of each list, or -1 */
  int last;             /* last of the pending ones */
  Attached * arrays;
  int narrays, maxarrays;
};

static void fail (const char * what)
{
  fprintf (stderr, "family-pool: %s\n", what);
  abort ();
}

static void * grow (void * a, size_t n, size_t size)
{
  if (size && n > (size_t) -1/size)
    fail ("out of memory");
  n *= size;
  a = realloc (a, n > 0 ? n : 1);
  if (!a)
    fail ("out of memory");
  return a;
}

/* The type of the pointer is not known here: copy it as bytes */
static void * get (const Attached * a)
{
  void * v;
  memcpy (&v, a->address, sizeof (void *));
  return v;
}

static void set (const Attached * a, void * v)
{
  memcpy (a->address, &v, sizeof (void *));
}

static size_t length (const FamilyPool * p, const Attached * a)
{
  return a->cells ? p->nroot + ((size_t) p->max << dimension) : (size_t) p->max;
}

/* ids are int */
static int limit (const FamilyPool * p)
{
  return (INT_MAX - p->nroot) >> dimension;
}

void family_reserve (FamilyPool * p, int max)
{
  if (max <= p->max)
    return;
  if (max > limit (p))
    fail ("too many cells for an int id");
  p->max = max;
  p->next = (int *) grow (p->next, max, sizeof (int));
  p->state = (unsigned char *) grow (p->state, max, 1);
  for (int i = 0; i < p->narrays; i++) {
    Attached * a = p->arrays + i;
    set (a, grow (get (a), length (p, a), a->size));
  }
}

FamilyPool * family_pool_new (int nroot, int max)
{
  if (nroot < 0 || max < 0)
    fail ("negative size");
  FamilyPool * p = (FamilyPool *) calloc (1, sizeof (FamilyPool));
  if (!p)
    fail ("out of memory");
  p->nroot = nroot;
  p->free = p->pending = p->last = -1;
  family_reserve (p, max ? max : FAMILY_POOL_MIN);
  return p;
}

void family_pool_destroy (FamilyPool * p)
{
  if (!p)
    return;
  while (p->narrays)
    family_detach_array (p, p->arrays [p->narrays - 1].address);
  free (p->arrays);
  free (p->next);
  free (p->state);
  free (p);
}

int family_alloc (FamilyPool * p)
{
  int f = p->free;
  if (f >= 0)
    p->free = p->next [f];
  else {
    if (p->end == p->max) {
      if (p->max == limit (p))
        fail ("too many cells for an int id");
      family_reserve (p, p->max > limit (p)/2 ? limit (p) : 2*p->max);
    }
    f = p->end++;
  }
  p->state [f] = USED;
  p->used++;
  return f;
}

void family_free (FamilyPool * p, int family)
{
  if (!family_is_used (p, family))
    fail ("freeing a family which is not in use");
  p->state [family] = PENDING;
  p->next [family] = p->pending;
  if (p->pending < 0)
    p->last = family;
  p->pending = family;
  p->used--;
}

void family_commit (FamilyPool * p)
{
  if (p->pending < 0)
    return;
  for (int f = p->pending; f >= 0; f = p->next [f])
    p->state [f] = FREE;
  p->next [p->last] = p->free;
  p->free = p->pending;
  p->pending = p->last = -1;
}

void family_attach_array (FamilyPool * p, void * address, size_t size,
                          int cells)
{
  Attached a = { address, size, cells };
  if (get (&a))
    fail ("the array to attach is not NULL");
  if (p->narrays == p->maxarrays) {
    p->maxarrays = p->maxarrays ? 2*p->maxarrays : 64;
    p->arrays = (Attached *) grow (p->arrays, p->maxarrays, sizeof (Attached));
  }
  set (&a, grow (NULL, length (p, &a), size));
  p->arrays [p->narrays++] = a;
}

void family_detach_array (FamilyPool * p, void * address)
{
  for (int i = 0; i < p->narrays; i++)
    if (p->arrays [i].address == address) {
      free (get (p->arrays + i));
      set (p->arrays + i, NULL);
      p->arrays [i] = p->arrays [--p->narrays];
      return;
    }
  fail ("detaching an array which is not attached");
}

int family_first (const FamilyPool * p, int family)
{
  return p->nroot + (family << dimension);
}

int family_used (const FamilyPool * p)
{
  return p->used;
}

int family_end (const FamilyPool * p)
{
  return p->end;
}

int family_max (const FamilyPool * p)
{
  return p->max;
}

int family_ids (const FamilyPool * p)
{
  return family_first (p, p->end);
}

int family_is_used (const FamilyPool * p, int family)
{
  return family >= 0 && family < p->end && p->state [family] == USED;
}
