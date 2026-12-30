/* dump() must only copy the fields which it writes, and leave all of them valid on the card.
   Then the other loops must still find the right values */

#include "utils.h"

scalar a[], b[], c[], d[];
face vector g[];

/* s.gpu.stored: -1 newer on the card, 0 the same on both sides, 1 newer on the CPU */
static void check (scalar s, int expected, const char * when)
{
#if _GPU
  if (s.gpu.stored != expected)
    fprintf (stderr, "error: %s: %s is %d, not %d\n", when, s.name, s.gpu.stored,
	     expected);
#endif
}

static void show (int step)
{
  printf ("# step %d\n", step);
  foreach_cell()
    if (is_leaf (cell)) {
      printf ("%d 0 0 1 1 %g %g", level, x, y);
#if dimension > 2
      printf (" %g", z);
#endif
      for (scalar s in {a, b, c, d, g.x, g.y})
	printf (" %.15g", s[]);
      printf ("\n");
    }
}

static void read_file (scalar s)        /* sets s to 0 before it */
{
  foreach()
    s[] = 0.;
  restore ("copies.dump", {s});
}

int main()
{
  init_grid (16);
  refine (level < 5 && x < 0.3);
  foreach()
    a[] = b[] = c[] = d[] = x + 2.*y;
  foreach_face()
    g.x[] = x;
  foreach_cell()                        /* now all of them are on the CPU */
    if (is_leaf (cell))
      continue;
  double sum = 0.;
  foreach (reduction(+:sum))            /* c is on both sides, d only on the CPU */
    sum += c[];
  foreach()
    a[] += c[];                         /* newer on the card */
  foreach()
    b[] = a[1] + 1.;
  foreach_face()
    g.x[] += 1.;

  /* writes a and d, not b, c and g */
  dump ("copies.dump", {a, d});
  check (a, 0, "written, was on the card");
  check (d, 1, "written, was on the CPU");
  check (b, -1, "not written");
  check (c, 0, "not written, on both sides");
  check (g.x, -1, "not written");

  /* a second file: newer values of a, and now also b */
  foreach()
    a[] = 3.*a[] + d[];
  dump ("copies.dump", {a, b});
  check (a, 0, "written again");
  check (b, 0, "written the second time");
  check (g.x, -1, "never written");

  /* the next traversal can write again: the values of all the fields come back, and
     the changes go to the card */
  foreach_cell()
    if (is_leaf (cell)) {
      c[] = b[] - g.x[];
      continue;
    }
  foreach()
    d[] = 2.*c[] + a[];
  show (1);

  /* a loop on the CPU, after a file: it changes b, and the card must see it */
  dump ("copies.dump", {a, b});
  foreach (cpu)
    b[] += g.x[];
  foreach()
    c[] = b[] + d[];
  show (2);
  read_file (a);
  show (3);
}
