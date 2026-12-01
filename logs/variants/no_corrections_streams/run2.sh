#!/bin/bash
cd /home/claude/prng
for m in 19 18 17; do ./sel33c istream raw 0x5EED7E00 $m | /home/claude/prbuild/RNG_test stdin32 -tlmax 32GB -multithreaded > camp/s33i/m$m.txt 2>&1; done
./sel33c istream raw 0x5EED7E00 16 | /home/claude/prbuild/RNG_test stdin32 -tlmax 256GB -multithreaded > camp/s33i/m16L.txt 2>&1
echo done > camp/s33i/DONE2
