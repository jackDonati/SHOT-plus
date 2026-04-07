# ContinualUDA

This code was developed within the [dAIEDGE 1st Open Call](https://daiedge.eu/news/we-present-our-first-open-calls), with support from the [dAIEDGE](https://daiedge.eu/) consortium. dAIEDGE is a project funded by the European Union's Horizon Europe call HORIZON-CL4-2022-HUMAN-02-02. The development of this repository was carried out independently by the authors and does not imply direct involvement or endorsement by the dAIEDGE consortium.

Part of the code is derived from [SHOT](https://github.com/tim-learn/SHOT). The original project was released under the MIT License. Most files have been substantially reworked. 

To reproduce the experiments, please refer to [code/uda_odt/experiments.ipynb](code/uda_odt/experiments.ipynb) and [code/uda_odt_cm/experiments.ipynb](code/uda_odt_cm/experiments.ipynb).



### Prerequisites:
- python >= 3.10
- pytorch == 2.9.0
- torchvision == 0.24.0
- numpy, scipy, sklearn, PIL, argparse, tqdm, timm

### Dataset:

- Please manually download the datasets [Office](https://drive.google.com/file/d/0B4IapRTv9pJ1WGZVd1VDMmhwdlE/view), [Office-Home](https://drive.google.com/file/d/0B81rNlvomiwed0V1YUxQdC1uOTg/view), [VisDA-C](https://github.com/VisionLearningGroup/taskcv-2017-public/tree/master/classification), [Office-Caltech](http://www.vision.caltech.edu/Image_Datasets/Caltech256/256_ObjectCategories.tar), [Paderborn Bearing Dataset (PU)](https://zenodo.org/records/15845309), and extract them under the appropriate directory in [code/data/](code/data/) subdivided by domains (in case of PU dataset, extract in [code/data/paderborn_bearing/raw/](code/data/paderborn_bearing/raw/)).


### Contact

- [giacomo.donati9@unibo.it](giacomo.donati9@unibo.it)
