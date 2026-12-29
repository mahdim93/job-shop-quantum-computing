# Builds the shared library loaded by python_modules/utilities.py
#   Linux, or Windows with MinGW:  make
#   Remove the compiled files:     make clean
CC = gcc
CFLAGS = -O2 -fPIC
SOURCES = main.c read_file.c pruning.c path_generation.c helpers/cJSON.c

ifeq ($(OS),Windows_NT)
TARGET = my_program.dll
else
TARGET = my_program.so
endif

$(TARGET): $(SOURCES) $(wildcard *.h helpers/*.h)
	$(CC) $(CFLAGS) -shared -o $@ $(SOURCES)

clean:
	rm -f my_program.so my_program.dll
