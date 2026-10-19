# House assets: attribution

The house in this folder is scene `val_930` of the `procthor-10k-val` split of
**MolmoSpaces** (Allen Institute for AI), converted by Ai2 from the AI2-THOR /
ProcTHOR-10K house and the THOR object library to MuJoCo MJCF.

- Source: https://huggingface.co/datasets/allenai/molmospaces
  (`mujoco/scenes/procthor-10k-val/20251217`, `mujoco/objects/thor/20251117`)
- Project: https://github.com/allenai/molmospaces
- License: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
  The MolmoSpaces code is Apache 2.0; only data is copied here.

Changes made when loading it in this demo (`scene.py`, `build_house`): all
joints removed (furniture, drawers and doors are static), collision geoms given
this demo's collision bits, the house's floor plane and sky-box dropped. Only
the files the scene references were copied; the ceiling variant was not.
