# Mikey's Maps

Satellite sea temperature, chlorophyll and currents off Northland, New Zealand, over marine charts and the seabed.
**Not to be used for navigational purposes.**

The site rebuilds itself every 3 hours (`.github/workflows/refresh.yml`). If a refresh fails, the last good version stays up, and the map says how old its data is.

- `pipeline/` fetches the satellite passes and makes the map data. `web/` is the page. `web/t/` holds chart and survey pictures, which do not change.
- The `state` branch holds the history of temperature breaks and the last current forecast.
- The current forecast needs two repository secrets, `COPERNICUSMARINE_SERVICE_USERNAME` and `COPERNICUSMARINE_SERVICE_PASSWORD`. Never put them in a file.

Sources and credits are in the app under Menu, About the data. They include LINZ (CC BY 4.0), GEBCO 2024, NOAA, NASA, IMOS and E.U. Copernicus Marine Service Information.
