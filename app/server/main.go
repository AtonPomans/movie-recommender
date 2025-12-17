package main

import (
    "bytes"
    "encoding/json"
    "log"
    "net/http"
    "os/exec"
		"os"
		"io"
		"strconv"
		"encoding/csv"
)

type Rating struct {
    MovieId int     `json:"movieId"`
    Rating  float64 `json:"rating"`
}

type FilterOptions struct {
		Genres []string `json:"genres"`
		MinYear int			`json:"minYear"`
		MaxYear int			`json:"maxYear"`
}

type RecommendRequest struct {
	Ratings []Rating `json:"ratings"`
	Filters FilterOptions `json:"Filters"`
}

type Movie struct {
    MovieId int    `json:"movieId"`
    Title   string `json:"title"`
}

var movies []Movie

//---------------------------------------------------------
// POST recommender
func recommendHandler(w http.ResponseWriter, r *http.Request) {

		log.Println("---- /recommend HIT ----")

    var req RecommendRequest
    if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
        http.Error(w, "Bad request", 400)
        return
    }

    payload, _ := json.Marshal(req)

		log.Println("Raw POST body:", string(payload))

    // call Python script
    cmd := exec.Command("python3", "/home/arpper/jupyter/cs4771/movie_recommender/scripts/recommend_backend.py")
    cmd.Stdin = bytes.NewReader(payload)

		out, err := cmd.CombinedOutput()
		if err != nil {
			log.Println("Python error:", string(out))
			http.Error(w, "Python failed: "+err.Error(), 500)
			return
		}

	log.Println("Python output:", string(out))

    // out, err := cmd.Output()
    // if err != nil {
    //     http.Error(w, err.Error(), 500)
    //     return
    // }

    w.Header().Set("Content-Type", "application/json")
    w.Write(out)
}

//---------------------------------------------------------
// GET movies for search on app
func moviesHandler(w http.ResponseWriter, r *http.Request) {
    w.Header().Set("Content-Type", "application/json")
    json.NewEncoder(w).Encode(movies)
}

//----------------------------------------------------------
func main() {
    log.Println("Starting Go recommender server on :8080")

		loadMovies()

    http.Handle("/", http.FileServer(http.Dir("client"))) // serve frontend
		http.HandleFunc("/movies", moviesHandler)
    http.HandleFunc("/recommend", recommendHandler)

    log.Fatal(http.ListenAndServe(":8080", nil))
}


// helper functions
//

func loadMovies() {
    path := "../data/ml-32m/movies.csv"
    log.Println("Loading:", path)

    file, err := os.Open(path)
    if err != nil {
        log.Fatal("could not open movies.csv:", err)
    }
    defer file.Close()

    reader := csv.NewReader(file)
    reader.FieldsPerRecord = -1

    // skip header
    header, err := reader.Read()
    log.Println("header:", header, "err:", err)

    count := 0

    for {
        row, err := reader.Read()
        if err == io.EOF {
            break
        }
        if err != nil {
            log.Println("csv read error:", err)
            break
        }

        id, _ := strconv.Atoi(row[0])
        title := row[1]

        movies = append(movies, Movie{MovieId: id, Title: title})
        count++
    }

    log.Printf("Loaded %d movies.\n", count)
}

