"""ARGO: Agentic Reconstruction of Physics-Grounded Growing Orchards from Videos.

A video taken along an orchard row becomes an Isaac Sim scene that renders the same views. This package holds the
command line, the configuration, the cameras, the scene layout, the Isaac Sim client, the renders and their comparison
with the frames, and the agents' VLM session. It drives ``reconstruction`` (poses, stereo depth, metric point cloud),
``reasoning`` (the foreground and background agents), ``refinement`` (tree refinement), ``ml_tuning`` (materials and
lighting), ``ltreesim`` (the trees, their physics and growth) and ``scenesim`` (the USD scene, the Isaac Sim service).
"""

__version__ = "0.1.0"
