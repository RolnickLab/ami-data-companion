# AMI Data Companion

Desktop app for analyzing images from autonomous insect monitoring stations using deep learning models

<table>
<tr>
<td>
<img width="200px" alt="Monitoring station deployment in field" src="https://user-images.githubusercontent.com/158175/212795444-3f638f4b-78f9-4f94-adf0-f2269427b441.png">
</td>
<td>
<img width="200px" alt="Screenshot of desktop application" src="https://user-images.githubusercontent.com/158175/212795253-6545c014-f82a-42c9-bd3a-919e471626cf.png">
</td>
<td>
<img width="200px" alt="Emerald moths detected in processed images" src="https://user-images.githubusercontent.com/158175/212794681-45a51172-1431-4475-87a8-9468032d6f7d.png">
</td>
</tr>
</table>

## Dependencies

- Requires Python >=3.10, <3.13 (tested on 3.10 and 3.12). Use [uv](https://docs.astral.sh/uv/) (recommended), [Anaconda](https://www.anaconda.com/), or [PyEnv](https://github.com/pyenv/pyenv) to manage Python versions.

## Installation (for non-developers)

Install (or upgrade) the package with the following command

```sh
pip install https://github.com/RolnickLab/ami-data-companion/archive/main.zip
```

Optionally test the installation with the following command

```sh
ami test pipeline
```

The AnyBug detector runs on [Ultralytics](https://docs.ultralytics.com/). This package installs it as `ultralytics-opencv-headless`, the build that Ultralytics publishes for servers, so `pip` and `uv` both install the headless build of OpenCV and no display libraries are needed. Do not also install the `ultralytics` package in the same environment: it adds `opencv-python`, which writes to the same `cv2` folder.

## Installation (for developers)

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) then clone and sync:

```sh
git clone git@github.com:RolnickLab/ami-data-companion.git
cd ami-data-companion
uv sync
```

To include the desktop GUI dependencies:

```sh
uv sync --extra gui
```

Test the whole backend pipeline without the GUI using this command

```sh
uv run ami test pipeline
```

Run all other tests with:

```sh
uv run ami test all
```

## GUI Usage

- Make a directory of sample images to test & learn the whole workflow more quickly.

- Launch the app by opening a terminal and then typing the command `ami gui`. You may need to activate your Python 3.10 environment first (`conda activate ami`).

- When the app GUI window opens, it will prompt you to select the root directory with your trapdata. Choose the directory with your sample images.

- The first time you process an image the app will download all of the ML models needed, which can take some time. _The status is only visible in the console!_

- **Important:** Look at the text in the console/terminal/shell to see the status of the application. The GUI may appear to hang or be stuck when scanning or processing a larger number of images, but it is not. For the time being, most feedback will only appear in the terminal.

- All progress and intermediate results are saved to a local database, so if you close the program or it crashes, the status will not be lost and you can pick up where it left off.

- The cropped images, reports, cached models & local database are stored in the "user data" directory which can be changed in the Settings panel. By default, the user data directory is in one of the locations below, You

  macOS:
  `~/Library/Application Support/trapdata/`

  Linux:
  `~/.config/trapdata`

  Windows:
  `%AppData%/trapdata`

A short video of the application in use can be seen here: https://www.youtube.com/watch?v=DCPkxM_PvdQ

## CLI Usage

Configure models and the image_base_path for the deployment images you want to process, then see the example workflow below. Help can be viewed for any of the subcommands with `ami export --help`.

### Settings

There are two ways to configure settings

1. Using the graphic interface:
   - Run `ami gui` and click Settings. This will write settings to the file `trapdata.ini`
2. Using environment variables
   - Copy `.env.example` to `.env` and edit the values, or
   - Export the env variables to your shell environment

The CLI will read settings from either source, but will prioritize environment variables. The GUI only reads from `trapdata.ini`.

Model weights and label maps are downloaded the first time each model is used. Most of the project's models are kept in the project's public object store, and their model classes name files by a path relative to it, so one setting decides where all of them come from. To download them from somewhere else, such as an object store on the same network as a compute cluster, set `AMI_MODEL_BASE_URL` in the environment or in `.env` (and `AMI_IMAGE_BASE_URL` for the sample trap images). The URL must use `https://`, so that a download cannot be swapped in transit; plain `http://` is accepted only for an object store on the same machine, reached as `localhost`, `127.0.0.1` or `::1`. A value with or without a trailing slash is accepted.

### Example workflow

The AMI Data Companion operates using a pipeline for data processing. By default it lists input images, finds detections in them, identifies which images need to be classified to moth species using a moth/nonmoth threshold, computes features for each object, and performs a photo-to-photo tracking procedure.

```sh
ami --help
ami test pipeline
ami show settings
ami import --no-queue
ami show sessions
ami queue sample --sample-size 10
ami queue status
ami run
ami show occurrences
ami queue all
ami run
ami queue status --watch  # Run in a 2nd shell or on another server connected to the same DB
ami show occurrences
ami export occurrences --format json --outfile denmark_sample.json --collect-images
```

The models, batch sizes, thresholds, etc. used for each step of the pipeline can be changed by modifying `.env`.

#### Example outputs

```sh
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━┓
┃ Queue                       ┃ Unprocessed ┃ Queued ┃ Done  ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━┩
│ Source images               │ 3500        │ 300    │ 200   │
│ Detected objects            │ 1200        │ 1100   │ 100   │
│ Unclassified objects        │ 0           │ 0      │ 50    │
│ Detections without features │ 0           │ 0      │ 50    │
│ Untracked detections        │ 0           │ 0      │ 50    │
└─────────────────────────────┴─────────────┴────────┴───────┘
```

The "queue" column indicates the type of objects in the queue, e.g., images, detections, etc. The "unprocessed" column indicates how many of those objects have not gone through the next step in the pipeline. The "queue" column indicates how many of those objects will be put through the pipeline once the `ami run` command is run.

For example, the outputs above indicate:

- **Source images**: out of a total of 4000 original source images, 500 were queued. 200 of the images in the queue have been processed into detections.
- **Detected objects**: In the 200 images, 1200 objects have been detected. All of were queued for the next steps of the pipeline. 100 have already moved into the next step
- **Unclassified objects**: 50 of the detections met the detection threshold. The lack of objects in the last 3 rows of the "unprocessed" and "queued" table means that all of these have had features generated for them, classifications have been saved from them, and tracking has been completed for them.

#### Troubleshooting queueing

```sh
ami queue --help
ami queue clear # Clear images that haven't been processed into detections
ami queue clear-everything # Clear queue for all of pipeline
ami queue reprocess-detections # Add all detections to the queue for reprocessing (e.g. use a different classifier)
ami queue unprocessed-images # Queue all images that have not been processed into detections
ami queue unprocessed-detections # Queue all detections that have not been processed in later steps of the pipeline
```

## Database

By default both the GUI and CLI will automatically create a local sqlite database by default. It is recommended to use a PostgreSQL database to increase performance for large datasets and
to process data from multiple server nodes.

You can test using PostgreSQL using Docker:

```sh
docker run -d -i --name ami-db -p 5432:5432 -e POSTGRES_HOST_AUTH_METHOD=trust -e POSTGRES_DB=ami postgres:14
docker logs ami-db --tail 100
```

Change the database connection string in the GUI Settings to `postgresql://postgres@localhost:5432/ami`
(or set it in the environment settings if only using the CLI)

Stop and remove the database container:

```sh
docker stop ami-db && docker remove ami-db
```

A script is available in the repo source to run the commands above.
`./scrips/start_db_container.sh`

## Adding new models

1. Create a new inference class in `trapdata/ml/models/classification.py` or `trapdata/ml/models/localization.py`. All models inherit from `InferenceBaseClass`, but there are more specific classes for classification and localization and different architectures. Choose the appropriate class to inherit from. It's best to copy an existing inference class that is similar to the new model you are adding.

2. Upload your model weights and category map somewhere publicly reachable over HTTPS, such as the project's object store or Hugging Face. For files in the project's object store, set `weights_path` and `labels_path` to paths relative to it, such as `moths/classification/<file>.pth`. They are joined to `AMI_MODEL_BASE_URL` when the model is loaded, so a deployment that sets that variable gets your model from the same place as all the others. For files hosted anywhere else, give the full `https://` URL and it is used as-is. The files are downloaded the first time the model is run. Alternatively, place the files in the local model cache yourself, named exactly as the last part of their URL (for example `fasterrcnn_resnet50_fpn_tz53qv9v.pt`); a file already there is used without downloading. The desktop app and the `ami` pipeline commands look in `USER_DATA_PATH/models/` (on macOS `~/Library/Application Support/trapdata/models`). The API server and the Antenna worker look in PyTorch's cache instead: `$TORCH_HOME/hub/models/`, by default `~/.cache/torch/hub/models/`. A model added this way is not available to other users unless they also add the files by hand. The category map json file is simply a dict of species names and their indexes in your model's last layer. See the existing category maps for examples.

3. Select your model in the GUI settings or set the `SPECIES_CLASSIFICATION_MODEL` setting. If the model inherits from `SpeciesClassifier` class, it will automatically become one of the valid choices.

## Clearing the cache & starting fresh

Remove the index of images, all detections and classifications by removing the database file. This will not remove the images themselves, only the metadata about them. The database is located in the user data directory.

On macOS:

```
rm ~/Library/Application\ Support/trapdata/trapdata.db
```

On Linux:

```
rm ~/.config/trapdata/trapdata.db
```

On Windows:

```
del %AppData%\trapdata\trapdata.db
```

## Running the web API

The model inference pipeline can be run as a web API using FastAPI. This is what the Antenna platform uses to process images.

To run the API, use the following command:

```sh
ami api
```

View the interactive API docs at http://localhost:2000/

By default the API offers every pipeline and loads the models for all of them when it starts. To offer only some pipelines, and load only their models, list their slugs in `AMI_PIPELINES`, separated by commas. The slugs are the keys of `PIPELINE_CHOICES` in `trapdata/api/pipelines.py`. The interactive API docs list only these pipelines, a request for any other pipeline is rejected, and an unknown slug stops the server at startup.

```sh
AMI_PIPELINES=moth_binary,global_moths_2024 ami api
```

The Antenna worker and `ami worker register` read the same setting.

## Defining pipelines

A pipeline is a list of steps, called pipeline stages, that the API server and the Antenna worker run on each image. Each pipeline stage runs one algorithm, which is one model. The pipelines on offer are the entries of `PIPELINE_CHOICES` in `trapdata/api/pipelines.py`, keyed by slug.

A pipeline has three kinds of pipeline stage, in this order:

1. The detector, which finds the insects in each image. Every pipeline has exactly one, and it comes first.
2. Zero or more filters. A filter is a classifier with `pass_labels`. Detections whose top label from the filter is one of the pass labels go on to the next pipeline stage. The other detections are returned with the filter's label, marked non-terminal.
3. The terminal classifier, which comes last and gives the detections that reach it their final label. It is marked `terminal=True`.

An algorithm, identified by its key, may appear only once in a pipeline, because each detection keeps one label per algorithm key. The detector must subclass `APIObjectDetector` and every classifier must subclass `APIMothClassifier`. A pipeline that breaks a rule raises an error that names the rule when `trapdata/api/pipelines.py` is imported, so the service does not start.

To add a pipeline from existing algorithms, add an entry to `PIPELINE_CHOICES`. This example detects insects, keeps the moths, and classifies them with the global species model:

```python
PIPELINE_CHOICES = {
    # ...
    "my_global_moths": PipelineDefinition(
        stages=(
            PipelineStage(algorithm=APIMothDetector),
            PipelineStage(algorithm=MothClassifierBinary, pass_labels=("moth",)),
            PipelineStage(algorithm=MothClassifierGlobal, terminal=True),
        ),
        name="Global moths (my deployment)",
    ),
}
```

`name` and `description` are what an operator sees when choosing a pipeline. Set them when the new pipeline uses the same terminal classifier as another pipeline, so the two can be told apart. `AMI_PIPELINES`, described above, selects which pipelines a deployment offers.

To add a detector:

1. Subclass `ObjectDetector` in `trapdata/ml/models/localization.py` with the model's weights, thresholds and post-processing. Set `api_only = True` if the desktop app cannot run it.
2. Add an API class in `trapdata/api/models/localization.py` that lists `APIObjectDetector` first and the new class second, and implements `save_results` for its output. The inherited `detect()` and `run()` then work on both the worker and the `/process` paths.
3. Add a `PipelineStage` constant for it next to `MOTH_DETECTOR` in `trapdata/api/pipelines.py`, and use that constant in new `PIPELINE_CHOICES` entries.

The AnyBug detector is an oriented-box (OBB) YOLO model that runs on Ultralytics. `YoloOBBObjectDetector` in `trapdata/ml/models/localization.py` holds the shared logic, so a new YOLO OBB detector is a subclass that sets its weights, their SHA-256 and its thresholds. The helpers it uses are public and can be used on their own:

- `obb_corners_to_xyxy(corners, image_shape=None)` converts the 4 corners of a rotated box to an upright `(x1, y1, x2, y2)` box in whole pixels, clamped to the image when its shape is given.
- `rgb_tensor_to_bgr_array(image)` converts an RGB tensor in [0, 1] to the BGR `uint8` array that Ultralytics and OpenCV expect.
- `load_ultralytics_yolo(weights_path, expected_sha256)` loads a checkpoint only if its checksum matches, with the online features of Ultralytics turned off.

## Running the Antenna Worker

The worker polls the Antenna platform API for queued image processing jobs, downloads images, runs detection and classification, and posts results back to Antenna.

**Setup:**

1. Get your Antenna auth token from your Antenna project settings
2. Configure the worker in `.env`:

```sh
AMI_ANTENNA_API_BASE_URL=https://antenna.insectai.org/api/v2  # Or your Antenna instance
AMI_ANTENNA_API_AUTH_TOKEN=your_token_here
AMI_ANTENNA_API_BATCH_SIZE=4
AMI_NUM_WORKERS=2  # Safe for REST API (atomic task dequeue)
# AMI_MODEL_BASE_URL=https://models.example.org/ami-models/  # Optional: download model weights from another object store
# AMI_PIPELINES=moth_binary,global_moths_2024  # Optional: process and register only these pipelines
```

**Register pipelines (optional):**

Register available ML pipelines with your Antenna projects. This registers the pipelines listed in `AMI_PIPELINES`, or every pipeline if it is not set, and loads their models to describe them. Registration only adds pipelines: if you later remove one from `AMI_PIPELINES`, Antenna keeps it registered for this service, so requests for it are rejected and queued jobs for it are not picked up until it is removed from the processing service in Antenna.

```sh
ami worker register --project 1 --project 2
# Or register for all accessible projects:
ami worker register
```

**Add the AnyBug pipelines to a worker that is already deployed:**

A worker offers the pipelines listed in its `AMI_PIPELINES` setting, so a new pipeline is not offered until it is added there and registered.

1. Update the code and run `uv sync`. This installs Ultralytics, which the AnyBug detector runs on.
2. Add the pipeline slug to `AMI_PIPELINES` in `.env`, for example `anybug_mixed_v2_insect_orders_2025`. If `AMI_PIPELINES` is not set, the worker already offers every pipeline. The slugs are the keys of `PIPELINE_CHOICES` in `trapdata/api/pipelines.py`.
3. Run `ami worker register`, with `--project` for each project that should see the pipeline. Antenna then lists it for this processing service.
4. Restart the worker, and the API service if the deployment runs one.
5. Check the worker log: the line "Checking for jobs for pipelines" must name the new slug.

On first use the worker downloads the detector weights (about 20 MB) from the model store and checks their SHA-256. It needs no other network access: Ultralytics is forced offline and sends no usage reports. Use the AnyBug pipelines on captures that have no detections yet, because Antenna does not merge boxes from two detectors.

**Run the worker:**

```sh
# Process the pipelines in AMI_PIPELINES, or all pipelines if it is not set:
ami worker

# Or name the pipeline(s) to process, which takes precedence over AMI_PIPELINES:
ami worker --pipeline moth_binary
ami worker --pipeline moth_binary --pipeline panama_moths_2024
```

The worker will:

1. Poll Antenna for jobs matching the specified pipeline(s)
2. Download images from the job queue
3. Run detection and classification
4. Post results back to Antenna
5. Repeat until queue is empty, then sleep and poll again

**Notes:**

- Multiple workers can run in parallel (they won't duplicate work)
- Auth token ties results to your Antenna project
- Worker continues running until interrupted (Ctrl+C)
- Safe to run multiple workers on different machines

For more information, see the [Antenna platform documentation](https://github.com/RolnickLab/antenna).

## Web UI demo (Gradio)

A simple web UI is also available to test the inference pipeline. This is a quick way to test models on a remote server via a web browser.

```sh
ami gradio
```

Open http://localhost:7861/

Use ngrok to temporarily expose localhost to the internet:

```sh
ngrok http 7861
```
