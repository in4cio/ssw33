#!/bin/bash
cd /home/claude/prng
for m in 31 28 24 20 16 12 8 4 1 -1; do
  ./sel33c istream raw 0x5EED7E00 $m | /home/claude/prbuild/RNG_test stdin32 -tlmax 32GB -multithreaded > camp/s33i/m$m.txt 2>&1
done
echo done > camp/s33i/DONE
