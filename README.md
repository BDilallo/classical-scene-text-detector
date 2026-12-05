Classical Scene-Text Detector on Total-Text
===========================================

A scene-text detector for the Total-Text dataset, built using classical
image-processing techniques.


Requirements
------------
Tested with Python 3.13.5 on Windows 11.

Libraries (install with: pip install -r requirements.txt):

    Library        Version   Used for
    OpenCV         4.12.0    all image processing
    NumPy          2.2.6     array operations
    scikit-image   0.25.2    skeletonization (stroke-width measurement)
    Shapely        2.2.0     polygon area, intersection and union
    PyYAML         6.0.3     reading configs/default.yaml

SciPy is installed automatically as a dependency of scikit-image.


External data
-------------

The Total-Text dataset is not included in this repository. Download its images
and ground truth from the official source:
https://github.com/cs-chan/Total-Text-Dataset

- Images
    Download totaltext.zip and unzip it into data/totaltext/, giving
    data/totaltext/Images/Train/ and data/totaltext/Images/Test/.

- Ground truth (legacy version, text file format)
    Download txt_format.zip and unzip it into data/totaltext/Groundtruth/, giving
    data/totaltext/Groundtruth/Train/ and data/totaltext/Groundtruth/Test/.

Create these folders if they do not exist. data/subsets/dev50.txt, the list of
image names in the dev50 set, is included.


How to run
----------
There is one executable file, main.py.

Run every command from the project folder:

    python main.py                                 list the commands
    python main.py standard-run                    all main results on Test
    python main.py check    [--set S]              check the scoring code (must print 1.0)
    python main.py detect   [--set S] [--debug N]  run and score the classical detector
    python main.py ablation [--set S]              run the ablation table

Options:
- --set S     picks the images: dev50 (50 Train images used for tuning),
                                val (the other 1,205 Train images),
                                test (the 300 Test images, the default).

- --debug N   saves the intermediate image of every stage for the first N
              images.

Examples:

    python main.py detect                         classical detector on test
    python main.py detect --set dev50             classical detector on dev50
    python main.py detect --set val --debug 5     on val, debug images for the first 5
    python main.py check --set dev50              scoring check on dev50
    python main.py ablation --set dev50           ablation table on dev50

standard-run runs check, detect --debug 8 and ablation, all on Test.


Results are printed and saved under outputs/.
