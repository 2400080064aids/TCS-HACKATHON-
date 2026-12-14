
/* =====================================
   AI PRODUCTION DISRUPTION MONITOR
   Dashboard JavaScript
===================================== */

let machineData = [];
let failureChart = null;


/* =====================================
   1. LOAD CSV DATASET
===================================== */

async function loadCSVData() {
    try {
        const response = await fetch("../data/ai4i2020.csv");

        if (!response.ok) {
            throw new Error("CSV file not found. Check data folder.");
        }

        const csvText = await response.text();

        const lines = csvText.trim().split(/\r?\n/);

        const headers = lines[0].split(",").map(h =>
            h.trim().replace(/^"|"$/g, "")
        );

        machineData = lines.slice(1).map(line => {
            const values = line.split(",");

            const record = {};

            headers.forEach((header, index) => {
                const value = values[index]?.trim().replace(/^"|"$/g, "");
                record[header] = value;
            });

            return record;
        });

        console.log("CSV loaded successfully!");
        console.log("Headers:", headers);
        console.log("Total records:", machineData.length);

        updateDashboard();

    } catch (error) {
        console.error("CSV Loading Error:", error);
    }
}


/* =====================================
   2. UPDATE DASHBOARD STATISTICS
===================================== */

function updateDashboard() {

    if (machineData.length === 0) return;

    const totalMachines = machineData.length;

    const failureRecords = machineData.filter(
        machine => Number(machine["Machine failure"]) === 1
    );

    const totalFailures = failureRecords.length;

    const riskPercentage =
        ((totalFailures / totalMachines) * 100).toFixed(1);

    document.getElementById("totalMachines").textContent =
        totalMachines.toLocaleString();

    document.getElementById("machinesAtRisk").textContent =
        totalFailures.toLocaleString();

    document.getElementById("predictedFailures").textContent =
        riskPercentage + "%";

    document.getElementById("productionStatus").textContent =
        "Dataset Loaded";

    updateFailureChart();

    console.log("Dashboard updated using CSV data.");
}


/* =====================================
   3. FAILURE ANALYSIS CHART
===================================== */

function updateFailureChart() {

    const canvas = document.getElementById("failureChart");

    if (!canvas || typeof Chart === "undefined") {
        console.log("Chart.js is not available.");
        return;
    }

    const failureTypes = [
        "TWF",
        "HDF",
        "PWF",
        "OSF",
        "RNF"
    ];

    const failureCounts = failureTypes.map(type => {

        return machineData.filter(machine =>
            Number(machine[type]) === 1
        ).length;

    });

    if (failureChart) {
        failureChart.destroy();
    }

    failureChart = new Chart(canvas, {

        type: "bar",

        data: {
            labels: failureTypes,

            datasets: [{
                label: "Failure Type Records",

                data: failureCounts,

                backgroundColor: [
                    "#38bdf8",
                    "#818cf8",
                    "#facc15",
                    "#fb923c",
                    "#4ade80"
                ],

                borderRadius: 6
            }]
        },

        options: {
            responsive: true,
            maintainAspectRatio: false,

            plugins: {
                legend: {
                    labels: {
                        color: "#e2e8f0"
                    }
                }
            },

            scales: {
                x: {
                    ticks: {
                        color: "#94a3b8"
                    },
                    grid: {
                        color: "#26364d"
                    }
                },

                y: {
                    beginAtZero: true,
                    ticks: {
                        color: "#94a3b8",
                        precision: 0
                    },
                    grid: {
                        color: "#26364d"
                    }
                }
            }
        }
    });
}


/* =====================================
   4. DEMO MACHINE ANALYSIS
===================================== */

function analyzeDemoMachine() {

    const result = document.getElementById(
        "predictionResult"
    );

    if (!result) return;

    result.innerHTML = `
        <h3 style="color:#38bdf8;">
            Dataset Analysis
        </h3>

        <p>
            Historical dataset records:
            ${machineData.length.toLocaleString()}
        </p>

        <p>
            ML prediction backend is not connected yet.
        </p>

        <p style="margin-top:10px;">
            Actual machine failure prediction
            will be available after backend integration.
        </p>
    `;
}


/* =====================================
   5. SIDEBAR NAVIGATION
===================================== */

function initializeNavigation() {

    const navLinks = document.querySelectorAll(".nav-link");

    navLinks.forEach(link => {

        link.addEventListener("click", function() {

            navLinks.forEach(item => {
                item.classList.remove("active");
            });

            this.classList.add("active");

        });

    });

}


/* =====================================
   6. INITIALIZE DASHBOARD
===================================== */

document.addEventListener("DOMContentLoaded", () => {

    initializeNavigation();

    const predictButton = document.getElementById("predictBtn");

    if (predictButton) {
        predictButton.addEventListener(
            "click",
            analyzeDemoMachine
        );
    }

    loadCSVData();

});
