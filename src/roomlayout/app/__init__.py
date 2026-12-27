"""The "Will it fit?" web app: one page, plus an optional local photo-to-3D server.

``static/index.html`` is self-contained: the fit check, the 3D room and the furniture run
in the browser. ``python -m roomlayout.app`` serves it and adds the photo room
(``photoroom.py``): photos -> an out-of-process reconstruction model -> a coloured point
cloud stretched to the walls the user measured (ADR-0011).
"""
