// NovaZero Phase 13 experimental engine: UCI front end.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "search.hpp"

using namespace nz12;

static std::string default_eval_file() {
    const char* env = getenv("NZ13_EVALFILE");
    if (env && *env) return env;
    return "artifacts/phase13/models/hkp_h128/nnue_hkp.nz13";
}

static Move parse_uci_move(const Position& pos, const std::string& s) {
    if (s.size() < 4) return MOVE_NONE;
    int ff = s[0] - 'a', fr = s[1] - '1', tf = s[2] - 'a', tr = s[3] - '1';
    if (ff < 0 || ff > 7 || fr < 0 || fr > 7 || tf < 0 || tf > 7 || tr < 0 || tr > 7) return MOVE_NONE;
    int promo = 0;
    if (s.size() >= 5) {
        char c = (char)tolower(s[4]);
        promo = c == 'n' ? KNIGHT : c == 'b' ? BISHOP : c == 'r' ? ROOK : c == 'q' ? QUEEN : 0;
    }
    return pos.find_move(fr * 8 + ff, tr * 8 + tf, promo);
}

static void handle_position(Position& pos, const std::vector<std::string>& tok) {
    const char* start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    size_t i = 1;
    std::string fen;
    if (tok.size() > 1 && tok[1] == "startpos") {
        fen = start;
        i = 2;
    } else if (tok.size() > 1 && tok[1] == "fen") {
        i = 2;
        while (i < tok.size() && tok[i] != "moves") {
            if (!fen.empty()) fen += ' ';
            fen += tok[i];
            ++i;
        }
    } else {
        return;
    }
    pos.set_fen(fen);
    if (i < tok.size() && tok[i] == "moves") {
        for (++i; i < tok.size(); ++i) {
            Move m = parse_uci_move(pos, tok[i]);
            if (m == MOVE_NONE) break;
            pos.make(m);
        }
    }
}

static uint64_t perft_impl(Position& pos, int depth) {
    if (depth <= 0) return 1;
    MoveList ml;
    pos.generate_moves(ml);
    uint64_t nodes = 0;
    for (int i = 0; i < ml.n; ++i) {
        if (!pos.make(ml.moves[i])) continue;
        nodes += perft_impl(pos, depth - 1);
        pos.unmake_move();
    }
    return nodes;
}

int main() {
    Position pos;
    pos.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    NnueWeights weights;
    std::string eval_file = default_eval_file();
    weights.load(eval_file);
    std::unique_ptr<Searcher> searcher = std::make_unique<Searcher>(pos, weights);
    std::thread worker;
    auto join_worker = [&]() {
        if (worker.joinable()) worker.join();
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream iss(line);
        std::vector<std::string> tok;
        std::string t;
        while (iss >> t) tok.push_back(t);
        if (tok.empty()) continue;
        const std::string& cmd = tok[0];
        if (cmd == "uci") {
            std::lock_guard<std::mutex> lk(io_mutex());
            printf("id name NovaZero13-Experimental\n");
            printf("id author NovaZero Phase 13\n");
            printf("option name Hash type spin default 64 min 1 max 4096\n");
            printf("option name Threads type spin default 1 min 1 max 1\n");
            printf("option name EvalFile type string default %s\n", eval_file.c_str());
            printf("uciok\n");
            fflush(stdout);
        } else if (cmd == "isready") {
            std::lock_guard<std::mutex> lk(io_mutex());
            printf("readyok\n");
            fflush(stdout);
        } else if (cmd == "setoption") {
            std::string name, value;
            for (size_t i = 1; i < tok.size(); ++i) {
                if (tok[i] == "name") {
                    ++i;
                    while (i < tok.size() && tok[i] != "value") {
                        if (!name.empty()) name += ' ';
                        name += tok[i++];
                    }
                    --i;
                } else if (tok[i] == "value") {
                    ++i;
                    while (i < tok.size()) {
                        if (!value.empty()) value += ' ';
                        value += tok[i++];
                    }
                    --i;
                }
            }
            if (name == "Hash") {
                int mb = atoi(value.c_str());
                if (mb > 0 && !searcher->searching.load()) searcher->set_hash_mb(mb);
            } else if (name == "EvalFile") {
                join_worker();
                eval_file = value;
                weights.load(eval_file);
            }
        } else if (cmd == "ucinewgame") {
            searcher->stop.store(true);
            join_worker();
            searcher->clear_state();
            pos.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        } else if (cmd == "position") {
            handle_position(pos, tok);
        } else if (cmd == "go") {
            searcher->stop.store(true);
            join_worker();
            Limits lim;
            lim.depth = 64;
            lim.infinite = false;
            std::vector<std::string> searchmoves;
            auto is_go_kw = [](const std::string& s) {
                return s == "depth" || s == "nodes" || s == "movetime" || s == "wtime" ||
                       s == "btime" || s == "winc" || s == "binc" || s == "movestogo" ||
                       s == "infinite" || s == "searchmoves";
            };
            for (size_t i = 1; i < tok.size(); ++i) {
                const std::string& k = tok[i];
                if (k == "depth" && i + 1 < tok.size()) lim.depth = atoi(tok[++i].c_str());
                else if (k == "nodes" && i + 1 < tok.size()) lim.nodes = atoll(tok[++i].c_str());
                else if (k == "movetime" && i + 1 < tok.size()) lim.movetime = atoi(tok[++i].c_str());
                else if (k == "wtime" && i + 1 < tok.size()) lim.wtime = atoi(tok[++i].c_str());
                else if (k == "btime" && i + 1 < tok.size()) lim.btime = atoi(tok[++i].c_str());
                else if (k == "winc" && i + 1 < tok.size()) lim.winc = atoi(tok[++i].c_str());
                else if (k == "binc" && i + 1 < tok.size()) lim.binc = atoi(tok[++i].c_str());
                else if (k == "movestogo" && i + 1 < tok.size()) lim.movestogo = atoi(tok[++i].c_str());
                else if (k == "infinite") lim.infinite = true;
                else if (k == "searchmoves") {
                    while (i + 1 < tok.size() && !is_go_kw(tok[i + 1])) {
                        searchmoves.push_back(tok[++i]);
                    }
                }
            }
            searcher->limits = lim;
            searcher->root_filter = searchmoves;
            worker = std::thread([&]() { searcher->run(); });
        } else if (cmd == "stop") {
            searcher->stop.store(true);
            join_worker();
        } else if (cmd == "eval") {
            searcher->stop.store(true);
            join_worker();
            acc_refresh(searcher->acc[0][0], searcher->acc[0][1], pos, weights);
            int cp = searcher->eval_cp(0);
            std::lock_guard<std::mutex> lk(io_mutex());
            printf("NNUE eval %d\n", cp);
            fflush(stdout);
        } else if (cmd == "perft") {
            int depth = tok.size() > 1 ? atoi(tok[1].c_str()) : 1;
            Position p = pos;
            uint64_t n = perft_impl(p, depth);
            std::lock_guard<std::mutex> lk(io_mutex());
            printf("perft %d %llu\n", depth, (unsigned long long)n);
            fflush(stdout);
        } else if (cmd == "d") {
            std::lock_guard<std::mutex> lk(io_mutex());
            printf("%s\n", pos.to_fen().c_str());
            printf("key %016llx\n", (unsigned long long)pos.key);
            fflush(stdout);
        } else if (cmd == "quit") {
            searcher->stop.store(true);
            join_worker();
            break;
        }
    }
    searcher->stop.store(true);
    join_worker();
    return 0;
}
