from pyproj import Proj


def degrees_to_utm(lat_list, lon_list, zone_number):
    assert type(zone_number) is int
    assert len(lat_list) == len(lon_list)

    tmp_projection = Proj(
        f"+proj=utm +zone={zone_number} +north +ellps=WGS84 +datum=WGS84 +units=m +no_defs"
    )

    eastings = []
    norhtings = []

    for lat, lon in zip(lat_list, lon_list):
        # print(lat,lon)
        easting, northing = tmp_projection(longitude=lon, latitude=lat)
        eastings.append(easting)
        norhtings.append(northing)

    return eastings, norhtings


if __name__ == "__main__":
    # station papa - zone 6
    papa_loc = degrees_to_utm([50], [-145], 6)
    print(f"{papa_loc}")

    # station aloha - zone 4
    papa_loc = degrees_to_utm([23], [-158], 4)
    print(f"{papa_loc}")
