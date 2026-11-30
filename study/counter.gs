// Hands out participant numbers 1, 2, 3, ... to the review study page.
//
// Set up once (about 5 minutes):
//   1. Go to https://script.google.com, click New project, and paste this whole file over the
//      code that is there. Name the project "review study counter".
//   2. Click Deploy > New deployment. Under "Select type" (the gear icon) choose Web app.
//      Execute as: Me.  Who has access: Anyone.  Click Deploy and allow access when asked.
//   3. Copy the Web app URL (https://script.google.com/macros/s/.../exec) and pass it to
//      `study build --counter-url <URL>`.
//
// The page asks for a number only when someone presses Start, and keeps it in their browser,
// so a reload doesn't take a new one. Nothing about the person is sent or stored here.
//
// Check where the count is: open <URL>?peek=1 in a browser. It shows the next number and when
// each number was handed out, without taking one.
// Start over (e.g. after testing): in the editor, choose resetCounter in the function menu and
// click Run.

function doGet(e) {
  const props = PropertiesService.getScriptProperties();
  if (e && e.parameter && e.parameter.peek) {
    return json_({ next: Number(props.getProperty("next") || 1), issued: JSON.parse(props.getProperty("issued") || "[]") });
  }
  const lock = LockService.getScriptLock();
  lock.waitLock(10000);  // two people pressing Start at the same moment still get different numbers
  try {
    const n = Number(props.getProperty("next") || 1);
    const issued = JSON.parse(props.getProperty("issued") || "[]");
    issued.push([n, new Date().toISOString()]);
    props.setProperties({ next: String(n + 1), issued: JSON.stringify(issued.slice(-200)) });
    return json_({ p: n });
  } finally {
    lock.releaseLock();
  }
}

function resetCounter() {
  PropertiesService.getScriptProperties().setProperties({ next: "1", issued: "[]" });
}

function json_(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj)).setMimeType(ContentService.MimeType.JSON);
}
