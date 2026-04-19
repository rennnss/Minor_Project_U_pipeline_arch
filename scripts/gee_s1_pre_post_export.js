// Google Earth Engine script: Export matched Sentinel-1 pre/post flood GeoTIFFs
// Goal: produce model-ready 2-band (VV, VH) GeoTIFFs for the same AOI with consistent acquisition settings.

// ---------------------------
// 1) USER CONFIG
// ---------------------------
var CONFIG = {
  // Replace with your AOI. Example polygon below.
  aoi: ee.Geometry.Polygon([
    [[85.290, 27.665], [85.290, 27.560], [85.450, 27.560], [85.450, 27.665]]
  ]),

  // Event date and windows around it.
  eventDate: '2024-01-15',
  preDays: 20,
  postDays: 20,
  preDaysFallback: 90,
  postDaysFallback: 90,

  // Sentinel-1 consistency filters.
  instrumentMode: 'IW',
  orbitPass: 'DESCENDING', // 'ASCENDING' or 'DESCENDING'

  // Optional: set to null if you do not want to force a specific relative orbit.
  // Example values are mission-dependent and location-dependent.
  requiredRelativeOrbit: null,

  // Export settings
  exportFolder: 'GEE_S1_Flood_Exports',
  exportPrefix: 'flood_site_01',
  scaleMeters: 10,
  crs: 'EPSG:4326',
  maxPixels: 1e13
};

// ---------------------------
// 2) HELPERS
// ---------------------------
function hasVvVh(img) {
  var tx = ee.List(img.get('transmitterReceiverPolarisation'));
  return tx.contains('VV').and(tx.contains('VH'));
}

function daysToEvent(img, eventDate) {
  var t = ee.Date(img.get('system:time_start'));
  var diffDays = t.difference(eventDate, 'day').abs();
  return img.set('abs_days_to_event', diffDays);
}

function printImageInfo(label, img) {
  print(label + ' image ID:', img.id());
  print(label + ' date:', ee.Date(img.get('system:time_start')).format('YYYY-MM-dd HH:mm:ss'));
  print(label + ' orbit pass:', img.get('orbitProperties_pass'));
  print(label + ' relative orbit:', img.get('relativeOrbitNumber_start'));
  print(label + ' polarisations:', img.get('transmitterReceiverPolarisation'));
}

function buildCandidates(baseCollection, eventDate, windowDays, isPreWindow) {
  var start = isPreWindow ? eventDate.advance(-windowDays, 'day') : eventDate;
  var end = isPreWindow ? eventDate : eventDate.advance(windowDays, 'day');
  return baseCollection
    .filterDate(start, end)
    .map(function(img) { return daysToEvent(img, eventDate); })
    .sort('abs_days_to_event');
}

// ---------------------------
// 3) BUILD COLLECTION
// ---------------------------
var eventDate = ee.Date(CONFIG.eventDate);

var s1Base = ee.ImageCollection('COPERNICUS/S1_GRD')
  .filterBounds(CONFIG.aoi)
  .filter(ee.Filter.eq('instrumentMode', CONFIG.instrumentMode))
  .filter(ee.Filter.eq('orbitProperties_pass', CONFIG.orbitPass))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
  .map(function(img) { return img.updateMask(img.select('VV').mask()); });

if (CONFIG.requiredRelativeOrbit !== null) {
  s1Base = s1Base.filter(ee.Filter.eq('relativeOrbitNumber_start', CONFIG.requiredRelativeOrbit));
}

var preCandidates = buildCandidates(s1Base, eventDate, CONFIG.preDays, true);
var postCandidates = buildCandidates(s1Base, eventDate, CONFIG.postDays, false);

var preCount = preCandidates.size().getInfo();
var postCount = postCandidates.size().getInfo();

print('Pre candidates count (primary):', preCount);
print('Post candidates count (primary):', postCount);

if (preCount === 0) {
  preCandidates = buildCandidates(s1Base, eventDate, CONFIG.preDaysFallback, true);
  preCount = preCandidates.size().getInfo();
  print('Pre candidates count (fallback):', preCount);
}

if (postCount === 0) {
  postCandidates = buildCandidates(s1Base, eventDate, CONFIG.postDaysFallback, false);
  postCount = postCandidates.size().getInfo();
  print('Post candidates count (fallback):', postCount);
}

if (preCount === 0) {
  throw new Error(
    'No PRE Sentinel-1 candidate found even after fallback window. '
    + 'Increase preDays/preDaysFallback or relax orbit/relative orbit filters.'
  );
}

if (postCount === 0) {
  throw new Error(
    'No POST Sentinel-1 candidate found even after fallback window. '
    + 'Increase postDays/postDaysFallback or relax orbit/relative orbit filters.'
  );
}

var preImage = ee.Image(preCandidates.first());
var postImage = ee.Image(postCandidates.first());

print('Has pre image:', 1);
print('Has post image:', 1);

printImageInfo('PRE', preImage);
printImageInfo('POST', postImage);

// ---------------------------
// 4) ENSURE MATCHED ORBIT WHEN POSSIBLE
// ---------------------------
// Prefer matching post image to selected pre image's relative orbit.
var preRelOrbit = ee.Number(preImage.get('relativeOrbitNumber_start'));
var postSameOrbit = postCandidates.filter(ee.Filter.eq('relativeOrbitNumber_start', preRelOrbit));

var postFinal = ee.Image(ee.Algorithms.If(
  postSameOrbit.size().gt(0),
  postSameOrbit.first(),
  postImage
));

print('Matched post orbit count:', postSameOrbit.size());
printImageInfo('POST_FINAL', postFinal);

// ---------------------------
// 5) PREPARE EXPORT IMAGES
// ---------------------------
// Keep exactly 2 bands in expected order: [VV, VH].
var preVVVH = preImage.select(['VV', 'VH']).toFloat().clip(CONFIG.aoi);
var postVVVH = postFinal.select(['VV', 'VH']).toFloat().clip(CONFIG.aoi);

// Optional quick visual checks
Map.centerObject(CONFIG.aoi, 11);
Map.addLayer(preVVVH.select('VV'), {min: -25, max: 0}, 'PRE VV');
Map.addLayer(postVVVH.select('VV'), {min: -25, max: 0}, 'POST VV');
Map.addLayer(postVVVH.select('VH'), {min: -32, max: -5}, 'POST VH');
Map.addLayer(CONFIG.aoi, {}, 'AOI');

// ---------------------------
// 6) EXPORT TO DRIVE AS GEOTIFF
// ---------------------------
var preDateStr = ee.Date(preImage.get('system:time_start')).format('YYYY-MM-dd').getInfo();
var postDateStr = ee.Date(postFinal.get('system:time_start')).format('YYYY-MM-dd').getInfo();

Export.image.toDrive({
  image: preVVVH,
  description: CONFIG.exportPrefix + '_pre_' + preDateStr,
  folder: CONFIG.exportFolder,
  fileNamePrefix: CONFIG.exportPrefix + '_pre_' + preDateStr + '_VVVH_2band',
  region: CONFIG.aoi,
  scale: CONFIG.scaleMeters,
  crs: CONFIG.crs,
  fileFormat: 'GeoTIFF',
  maxPixels: CONFIG.maxPixels
});

Export.image.toDrive({
  image: postVVVH,
  description: CONFIG.exportPrefix + '_post_' + postDateStr,
  folder: CONFIG.exportFolder,
  fileNamePrefix: CONFIG.exportPrefix + '_post_' + postDateStr + '_VVVH_2band',
  region: CONFIG.aoi,
  scale: CONFIG.scaleMeters,
  crs: CONFIG.crs,
  fileFormat: 'GeoTIFF',
  maxPixels: CONFIG.maxPixels
});

// Optional: export post-pre difference stack for diagnostics only.
var delta = postVVVH.subtract(preVVVH).rename(['dVV', 'dVH']);
Export.image.toDrive({
  image: delta,
  description: CONFIG.exportPrefix + '_delta_' + preDateStr + '_to_' + postDateStr,
  folder: CONFIG.exportFolder,
  fileNamePrefix: CONFIG.exportPrefix + '_delta_' + preDateStr + '_to_' + postDateStr,
  region: CONFIG.aoi,
  scale: CONFIG.scaleMeters,
  crs: CONFIG.crs,
  fileFormat: 'GeoTIFF',
  maxPixels: CONFIG.maxPixels
});

print('Export tasks created. Open the Tasks tab in the Code Editor and click Run for each task.');
