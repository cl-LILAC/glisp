(asdf:defsystem "glisp"
  :description "Generix LIsp Shader Processor — typed Common Lisp to GLSL ES 3.00 fragment shader compiler and pure-CL CPU fallback"
  :version "0.1.0"
  :serial t
  :components
  ((:module "lisp"
    :serial t
    :components
    ((:file "compiler")
     (:file "optimize")
     (:file "autodiff")
     (:file "stages")
     (:file "workers")
     (:file "cpu")
     (:file "simd-x86-64")
     (:file "simd-arm64")
     (:file "library")))))

(asdf:defsystem "glisp/egl"
  :description "Standalone surfaceless EGL/GLES3 offscreen GPU execution runtime for glisp"
  :version "0.1.0"
  :depends-on ("glisp")
  :serial t
  :components
  ((:module "lisp"
    :serial t
    :components
    ((:file "egl")
     (:file "graph")))))
