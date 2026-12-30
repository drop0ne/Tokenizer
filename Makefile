CC ?= cc
CXX ?= c++
PYTHON ?= python3
WARN = -Wall -Wextra -Wpedantic -Wconversion
CFLAGS ?= -O2
CXXFLAGS ?= -O2
COMMON = common/unicode.h common/categories.inc common/cli.h
LEX = build/tokenizer-c build/tokenizer-cpp
BPE = build/bpe-c build/bpe-cpp

.PHONY: all lexical bpe test test-lexical test-bpe clean
all: lexical bpe
lexical: $(LEX)
bpe: $(BPE)

build:
	mkdir -p build

build/tokenizer-c: c/main.c c/tokenizer.c c/tokenizer.h $(COMMON) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -std=c11 c/main.c c/tokenizer.c $(LDFLAGS) -o $@

build/tokenizer-cpp: cpp/main.cpp cpp/tokenizer.hpp $(COMMON) | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(WARN) -std=c++17 cpp/main.cpp $(LDFLAGS) -o $@

build/bpe-c: c/bpe_main.c c/bpe.c c/bpe.h common/bpe_cli.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -std=c11 c/bpe_main.c c/bpe.c $(LDFLAGS) -o $@

build/bpe-cpp: cpp/bpe_main.cpp cpp/bpe.hpp common/bpe_cli.h | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(WARN) -std=c++17 cpp/bpe_main.cpp $(LDFLAGS) -o $@

test: test-lexical test-bpe
test-lexical: lexical
	$(PYTHON) tests/test_cli.py
test-bpe: bpe
	$(PYTHON) tests/test_bpe.py
	$(PYTHON) tests/test_imports.py

clean:
	$(RM) $(LEX) $(BPE)

.PHONY: test-stream stress
test: test-stream
test-stream: bpe
	$(PYTHON) tests/test_stream.py
stress: bpe
	$(PYTHON) tests/stress_stream.py
