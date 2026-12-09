# Filming a row

ARGO reconstructs one row from the video frames of a single pass along it. The images below show how you can film the videos to reconstruct your own orchard.

**One pass along the row.** Move along one side of the row, from one end to the other, with the camera facing the trees.

![The camera path along one side of the row, with the camera's view drawn at eleven of the 500 frames](figures/capture_path.jpg)

**Distance and spacing.** The camera stays about 2 m from the row and takes a frame every 7.5 cm, so each tree appears in many frames.

![The same path seen from above](figures/capture_top.jpg)

**The camera.** It is about 1.6 m above the ground, held upright (portrait), and looks straight at the row.

![Three camera positions next to the row](figures/capture_camera.jpg)

**The frames.** Each frame shows the trees from the ground to their tops, together with the trellis posts and wires.

![The frames recorded at those three positions](figures/capture_frames.jpg)

## Checklist

- Film one side of one row in a single pass at a steady pace.
- Keep the whole tree in the frame, from the ground to the top.
- Include the trellis posts. Their height (`post_height_m`) sets the metric scale.
- Save the frames as portrait images of 1200 × 1920 pixels, the size the pipeline works with.
- Name them in filming order: `frame_00001.png`, `frame_00002.png`, and so on.

To cut a video into frames:

```bash
ffmpeg -i my_row.mp4 data/my_orchard/row1/frame_%05d.png
```
