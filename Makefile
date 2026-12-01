# TestU01 must be installed; set TU01 to its prefix (headers in $(TU01)/include, libraries in $(TU01)/lib).
TU01 ?= /usr/local
CC = gcc
CFLAGS = -O3 -march=native
TLIBS = -I$(TU01)/include -L$(TU01)/lib -ltestu01 -lprobdist -lmylib -lm -Wl,-rpath,$(TU01)/lib
BIN = bin

all: $(BIN)/ssw33_portable $(BIN)/ssw33_avx512 $(BIN)/no_corrections_avx512 $(BIN)/no_carry_avx512 $(BIN)/no_rotation_scalar \
     $(BIN)/small_enumeration $(BIN)/small_enumeration_parity $(BIN)/no_carry_period $(BIN)/jump_timing $(BIN)/competitors $(BIN)/xoshiro_jump

$(BIN):
	mkdir -p $(BIN)
$(BIN)/ssw33_portable: src/ssw33_portable.c | $(BIN)
	$(CC) $(CFLAGS) $< -o $@
$(BIN)/%: src/%.c | $(BIN)
	$(CC) $(CFLAGS) $< $(TLIBS) -o $@
$(BIN)/%: variants/%.c | $(BIN)
	$(CC) $(CFLAGS) $< $(TLIBS) -o $@
$(BIN)/%: analysis/%.c | $(BIN)
	$(CC) $(CFLAGS) $< -lm -o $@
$(BIN)/%: bench/%.c | $(BIN)
	$(CC) $(CFLAGS) $< -o $@

check: all
	$(BIN)/ssw33_avx512 check && $(BIN)/ssw33_avx512 check0
	$(BIN)/ssw33_portable dump 0x1234567 > /tmp/ssw33_p.txt && $(BIN)/ssw33_avx512 dump raw 0x1234567 > /tmp/ssw33_v.txt && cmp /tmp/ssw33_p.txt /tmp/ssw33_v.txt && echo "portable == AVX-512"

clean:
	rm -rf $(BIN)
.PHONY: all check clean
