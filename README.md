# GlobalColor
A proposed method to determine the mean color of large geographic regions.

Maps and satellite images show the world from above. Standing on the ground we
see far more: brick, foliage, shopfronts, sky. This project measures the colour
of places as seen from the ground and compares it with the view from orbit.

## London pilot (2026)

The `globalcolor` package samples street-level photographs across London,
measures their colour, and writes the result for a 3D viewer.

- **Ground view:** about 82,000 Mapillary street-level images, up to 30 per
  hexagonal map cell (H3 resolution 8, roughly 0.7 km2 each).
- **Vertical view:** the Sentinel-2 cloudless satellite mosaic, measured over
  the same cells.
- **Two measures per cell:** the *average* colour, and a *character palette* of
  five dominant colours weighted towards saturated ones.
- **Colour space:** everything is averaged and clustered in Oklab, a perceptual
  colour space, so a mean is the colour the eye would call "in between".
- **Exposure filter:** night, blown-out and blank frames are left out.

### Viewer

    cd viewer
    python -m http.server 8791

Then open http://localhost:8791. It has a 3D map and a 3D colour-space plot,
each showing street level, satellite, or both side by side.

### Running the pipeline

    python -m venv ~/GlobalColorData/venv
    ~/GlobalColorData/venv/bin/pip install -r requirements.txt
    cp .env.example .env        # then add your MAPILLARY_TOKEN

    python -m globalcolor plan london        # list coverage, estimate download size
    python -m globalcolor download london --yes
    python -m globalcolor satellite london
    python -m globalcolor export london      # writes viewer/data/london.json

Images and the working database are stored outside the repository, in
`~/GlobalColorData` by default (set `GLOBALCOLOR_DATA` to move them). Settings
such as cell size, images per cell and filter thresholds are in
`globalcolor/config.py`.

### Data sources and attribution

- Street-level imagery: [Mapillary](https://www.mapillary.com), CC BY-SA.
  Images are not redistributed here; the viewer links to them on Mapillary.
- Satellite: EOxCloudless https://cloudless.eox.at by EOX IT Services GmbH
  (Contains modified Copernicus Sentinel data 2017), CC BY 4.0.
- Basemap: CARTO, OpenStreetMap contributors.

## Original study (2020)

The scripts below are the original approach and are kept for reference.

colorFinderMulti.py

A process designed to take images of separate cities as an input and output the
average color of the cities. Images are imported using glob and OpenCV libraries.
The image information and associated labels are then stored in Numpy nd arrays
and processed using a combination of Numpy, Scipy, and cv2 tools and finally
visualised using matplotlib.

The goal is really to understand color information received by the human eye
(detailed theory is detailed in separate more detailed documentation) through the
analysis of digital imagery. Theoretically, a color camera seeing what human eyes
see would be the perfect tool for this study and hence the next best thing must
be attempted. This was to mass collect relevant smart phone and camera
data from reliable resources. This considering the smart phone or digital camera
to be the sample swab taking discrete samples of the global color population.

Two initial resources were utilised - Flickr and iPhoto

colorFinderMulti.py is run as a typical python file from terminal. The dependencies have been listed in requirements.txt for the user to pre install.

Additionally the user should modify line 174 as shown below, to whichever is desirable for their image-file-management.

![](images/importpath.png)

With the current setup this import will pull all images of .jpg format from then
city root folder - 'folder'.

In the 'runAllCities()' function, a list (citiesList) contains the names of All
the cities relevant to the study. Naturally, runAllCities(), will pass all these
strings through the import process to import images relevant to listed city names
in the root import folder.

![](images/citieslist.png)

Start up sequence of colorFinderMulti.py:

![](images/beginning.png)

All process annotated with print outputs to inform progress:

![](images/running.png)

When fully processed, the algorithm will plot all images of each city:

![](images/images.png)

Additionally a plot of all images means will be shown (small tiles representing
    the mean color of each image)

![](images/canvas.png)

Finally, a 3 space plot will be shown, a 3 dimensional cartesian co-ordinate DataFrame
with B, G, R being represented on X, Y, Z axis respectively. Each image has between
plotten in this co-ordinate frame corresponding to the BGR value of its mean color.

The aim here is to visually represent any apparent clustering in the data.

![](images/3space.png)



Shephard: Means of collecting image data for the study.
