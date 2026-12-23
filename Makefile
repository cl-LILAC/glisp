SBCL         ?= sbcl
CC           ?= cc
CFLAGS       := -std=c11 -O2 -g -fPIC -Wall -Wextra -Werror -pthread
EGL_CFLAGS   := $(shell pkg-config --cflags egl glesv2 2>/dev/null)
EGL_LIBS     := $(shell pkg-config --libs egl glesv2 2>/dev/null || echo "-lEGL -lGLESv2")
SBCL_HEAP_MB ?= 512
BUILD_DIR    := build
EGL_SO       := $(BUILD_DIR)/libglisp_egl.so

.PHONY: all egl test-compiler test-egl test bench bench-egl clean

all: egl

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

egl: $(EGL_SO)

$(EGL_SO): c/glisp_egl.c c/glisp_egl.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(EGL_CFLAGS) -shared c/glisp_egl.c -o "$(EGL_SO).tmp" $(EGL_LIBS) -lm
	mv -f "$(EGL_SO).tmp" "$(EGL_SO)"

test-compiler:
	$(SBCL) --dynamic-space-size $(SBCL_HEAP_MB) --noinform --non-interactive --load tests/test-glisp.lisp

test-egl: egl
	$(SBCL) --dynamic-space-size $(SBCL_HEAP_MB) --noinform --non-interactive --load tests/test-glisp-egl.lisp

test: test-compiler test-egl

bench:
	$(SBCL) --dynamic-space-size $(SBCL_HEAP_MB) --noinform --non-interactive --load tests/bench-glisp.lisp

bench-egl: egl
	$(SBCL) --dynamic-space-size $(SBCL_HEAP_MB) --noinform --non-interactive --load tests/bench-glisp-egl.lisp

clean:
	rm -rf $(BUILD_DIR)
