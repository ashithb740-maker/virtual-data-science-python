# Task 4 — Location-Based Analysis: Findings

## Dataset
The supplied dataset contains 9,551 restaurant records and 21 columns, with 141 distinct city labels. The analysis uses City, Locality, Latitude, Longitude, Aggregate rating, Cuisines and Price range.

## Method
Coordinates were considered usable when both values were present, within valid geographic ranges, and not both zero. City-level average ratings exclude missing ratings. Comparisons of city ratings require at least 20 restaurant records.

## Findings
- 9,054 records have usable latitude/longitude coordinates.
- New Delhi has 5,473 records, Gurgaon 1,118, and Noida 1,080.
- Dataset-wide mean aggregate rating is 2.666 (missing ratings excluded).
- Among cities with at least 20 restaurants, London has the highest mean rating in this dataset: 4.535 across 20 restaurants.

## Conclusion
Restaurant concentration is uneven across cities. Combining map visualization with city-wise counts, average ratings, cuisine diversity and price range provides a useful descriptive view of the dataset. These results do not establish that location causes rating differences.

## Limitations
The dataset is a snapshot; some coordinates are missing or invalid; city labels are not standardized across countries; and city averages depend on restaurant mix and sample size.
