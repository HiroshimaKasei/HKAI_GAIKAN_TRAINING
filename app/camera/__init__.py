"""Cameras for collecting training images.

``base`` holds what every camera offers, ``imaging_source`` and ``directshow`` the two kinds of
cameras, ``worker`` the thread that owns an open camera, ``capture`` the saving of pictures into a
project.  Nothing here is used by training or inference.
"""
