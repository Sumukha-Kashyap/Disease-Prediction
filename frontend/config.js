window.APP_CONFIG = {
    API_BASE_URL: (window.location.origin && window.location.origin.startsWith("http")) 
        ? window.location.origin + "/api" 
        : "http://127.0.0.1:8000/api"
};