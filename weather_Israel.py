from mcp.server.fastmcp import FastMCP
from playwright.async_api import TimeoutError as PlaywrightTimeout
from playwright.async_api import async_playwright

mcp = FastMCP("weather-Israel")

FORECAST_URL = "https://www.weather2day.co.il/forecast"

SEARCH_INPUT = "#city_search_forecast"
CITY_ITEMS = ".weather-location-forecast .autocomplete-items > div"

EXTRACT_FORECAST_JS = """
() => {
    const clean = (text) => text.replace(/\\s+/g, " ").trim();
    const lines = [];

    const current = document.querySelector(".current-weather-panel.is-active");
    if (current) lines.push("מזג האוויר עכשיו: " + clean(current.innerText));

    for (const day of document.querySelectorAll("#ecmwf details")) {
        const title = day.querySelector("summary.hourly_day");
        if (!title) continue;
        lines.push("", clean(title.textContent));

        for (const row of day.querySelectorAll("tr.hourly_data")) {
            const parts = [clean(row.querySelector("th").textContent)];
            for (const cell of row.querySelectorAll("td")) {
                const label = cell.querySelector("img")?.alt || cell.querySelector("i")?.title || "";
                parts.push(clean(label.replace("כיוון הרוח", "רוח") + " " + cell.textContent));
            }
            lines.push(parts.filter(Boolean).join(" "));
        }
    }
    return lines.join("\\n").trim();
}
"""

_playwright = None
_browser = None
_page = None

@mcp.tool()
async def open_weather_forecast_israel() -> str:
    """Open the Israeli weather forecast website in a browser.

    This is step 1 of 4 for getting a forecast for a city in Israel.
    Next, call enter_weather_forecast_city_israel.
    """
    global _playwright, _browser, _page

    if _playwright is None:
        _playwright = await async_playwright().start()
    if _browser is None or not _browser.is_connected():
        _browser = await _playwright.chromium.launch(channel="chrome", headless=False)
        _page = None
    if _page is None or _page.is_closed():
        _page = await _browser.new_page()

    try:
        await _page.goto(FORECAST_URL, wait_until="domcontentloaded", timeout=60_000)
        await _page.locator(SEARCH_INPUT).wait_for(state="visible")
    except PlaywrightTimeout:
        return "Error: the forecast page did not load in time."

    return "Forecast page is open. Next: enter the city name."

@mcp.tool()
async def enter_weather_forecast_city_israel(city: str) -> str:
    """Type a city name into the search field of the open forecast page.

    This is step 2 of 4. Call open_weather_forecast_israel first.
    Next, call select_weather_forecast_city_israel.

    Args:
        city: City name in Hebrew (e.g. ירושלים, חיפה)
    """
    if _page is None or _page.is_closed():
        return "Error: page is not open. Call open_weather_forecast_israel first."

    try:
        search = _page.locator(SEARCH_INPUT)
        await search.fill("")
        await search.press_sequentially(city, delay=100)
        items = _page.locator(CITY_ITEMS)
        await items.first.wait_for(state="visible", timeout=10_000)
    except PlaywrightTimeout:
        return f"Error: no cities found for '{city}'."

    return f"Cities in the list: {await items.all_inner_texts()}. Next: select the city."

@mcp.tool()
async def select_weather_forecast_city_israel() -> str:
    """Select the first city in the dropdown list and open its forecast page.

    This is step 3 of 4. Call enter_weather_forecast_city_israel first.
    Next, call get_weather_forecast_content_israel.
    """
    if _page is None or _page.is_closed():
        return "Error: page is not open. Call open_weather_forecast_israel first."

    try:
        first_city = _page.locator(CITY_ITEMS).first
        old_url = _page.url
        await first_city.click(timeout=10_000)
        await _page.wait_for_url(
            lambda url: url != old_url, wait_until="domcontentloaded", timeout=30_000
        )
    except PlaywrightTimeout:
        return "Error: could not select a city from the list."

    return f"Forecast page is open in the browser: {await _page.title()} ({_page.url})"

@mcp.tool()
async def get_weather_forecast_content_israel() -> str:
    """Read the forecast data from the open city page, to answer the user's question.

    This is step 4 of 4. Call select_weather_forecast_city_israel first.
    Returns the current weather and an hourly forecast for the coming days.
    The first day in the forecast is today. Answer only from this data.
    """
    if _page is None or _page.is_closed():
        return "Error: page is not open. Call open_weather_forecast_israel first."

    content = await _page.evaluate(EXTRACT_FORECAST_JS)
    if "תחזית שעתית" not in content:
        return "Error: no forecast found. Call select_weather_forecast_city_israel first."

    return f"{await _page.title()}\n{content}"

def main():
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
