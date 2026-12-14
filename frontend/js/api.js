
const API_BASE_URL = "http://127.0.0.1:5000/api";

// GET request function
async function getData(endpoint) {
    try {
        const response = await fetch(
            `${API_BASE_URL}${endpoint}`
        );

        if (!response.ok) {
            throw new Error("API request failed");
        }

        return await response.json();

    } catch (error) {
        console.error("API Error:", error.message);
        return null;
    }
}

// POST request function
async function postData(endpoint, data) {
    try {
        const response = await fetch(
            `${API_BASE_URL}${endpoint}`,
            {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify(data)
            }
        );

        if (!response.ok) {
            throw new Error("API request failed");
        }

        return await response.json();

    } catch (error) {
        console.error("API Error:", error.message);
        return null;
    }
}
