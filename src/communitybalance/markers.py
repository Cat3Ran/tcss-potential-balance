# -*- coding: utf-8 -*-
"""Marker values for potential edges and potential nodes.

A potential edge is written as ``POTENTIAL_EDGE`` inside ``A`` and a potential node
as ``POTENTIAL_NODE`` inside ``N``; no separate edge mask is used anywhere.  The
marker is the value the energy formula sees, so changing the constant changes the
numerical weight of the potential state directly, without touching any mechanism.

``A[i, j] == 0`` means that no edge exists, ``A[i, j] in {-1, +1}`` is an explicit
sign, and ``A[i, j] == POTENTIAL_EDGE`` is a potential edge.
"""
POTENTIAL_EDGE = 0.0
POTENTIAL_NODE = 0.0
