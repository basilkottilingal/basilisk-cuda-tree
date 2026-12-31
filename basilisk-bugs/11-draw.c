/* draw.h does not compile with the GPU grids */
#include "view.h"
scalar s[];

int main()
{
  init_grid (16);
  foreach()
    s[] = x;
  view (tx = -0.5, ty = -0.5, width = 200, height = 200, samples = 1);
  squares ("s", min = 0, max = 1);
  save ("11-draw.ppm");
}
