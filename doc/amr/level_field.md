# Level fields

`inc/damn/amr/level_field.hpp`: a field's values over a level, every rank's (collective), e.g. for
tests and plots. Boxes are what moves:

- `LevelFieldBuilder::add(box, value_at)`: a patch's domain box, its values in C order;
- `gather(comm)`: every rank's boxes and values on every rank (a box as its `2 dim` ints, the
  values as one block);
- `build()`: the boxes made disjoint. Where patches share points (primal borders), the first box
  added (rank by rank, patch by patch) keeps them; each later box is what the boxes before it
  leave of it (`Box::remove`).

`LevelField`: those boxes, their values box after box (each in C order), and per direction whether
the field is dual there (a point at index + 1/2 cells). Points are derived from the boxes where
needed.

Tests: `tst/damn/mpi/test_mpi_level_field.cpp`, on any number of ranks.
