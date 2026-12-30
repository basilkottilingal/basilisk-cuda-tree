/* fraction() in 3D: each call loses the 3 components of `as`, in fractions() */
#include "fractions.h"

int main()
{
  init_grid (8);
  scalar f[];
  for (int i = 0; i < 4; i++) {
    fraction (f, sq(0.3) - sq(x) - sq(y) - sq(z));
    fprintf (stderr, "call %d: %d fields\n", i + 1, (int) (datasize/sizeof(real)));
  }
}
