# Data licences and attribution

The MIT licence in `LICENSE` covers **code only**. Data files carry the terms
of their original publishers, and one of them imposes obligations on anyone
who redistributes derived files. Read this before reusing `data/processed/`.

## OpenStreetMap-derived files — share-alike applies

`data/processed/sf_drive_network.graphml` and
`data/processed/staten_island_drive_network.graphml`, and every travel-time
matrix derived from them, are **derived from OpenStreetMap data**.

OpenStreetMap is © OpenStreetMap contributors and is licensed under the
[Open Data Commons Open Database License (ODbL) v1.0](https://opendatacommons.org/licenses/odbl/).
This is a **share-alike** licence. If you redistribute these files, or a
database derived from them, you must:

- attribute OpenStreetMap contributors,
- distribute any derived database under ODbL, and
- not apply technical restrictions that limit others' exercise of the licence.

Note that this obligation attaches to the *derived database*, not to analysis
results computed from it.

## San Francisco dispatch data

Fire Department and Emergency Medical Services Dispatched Calls for Service,
published by the City and County of San Francisco through the DataSF portal
(dataset `nuek-vuh3`). Released as open data under the
[DataSF terms of use](https://datasf.org/opendata/terms-of-use/). Records are
de-identified by the publisher.

## New York City dispatch data

EMS Incident Dispatch Data (`76xm-jjuj`) and FDNY Firehouse Listing
(`hc8x-tcnd`), published by the City of New York through the NYC Open Data
portal under the
[NYC Open Data terms of use](https://www.nyc.gov/html/data/terms.html).

The EMS dataset is aggregated to ZIP-code level by the publisher specifically
to preclude re-identification. It contains no personal identifiers, no patient
names and no clinical information. This de-identification is a stated
limitation of the study in this repository, since it prevented the use of
exact incident coordinates.

## Derived analysis outputs

Result files under `experiments/` are aggregate statistics computed by
the code in this repository. They contain no record-level data and are covered
by the MIT licence alongside the code.

## Ethics

The study did not involve human participants, human tissue or animals. All
analyses used only publicly available, fully de-identified administrative
records, so ethical approval and informed consent were not applicable.
