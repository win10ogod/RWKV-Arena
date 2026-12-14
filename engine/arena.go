// Quick VS worker. The parent owns both binary pipes.
package main

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"iter"
	"math"
	"os"
	"strconv"
	"strings"

	"github.com/ikemen-engine/beep/speaker"
)

const chunk = audioFrequency / 60

type arenaWorker struct {
	lane                   int
	multi, audit, ended    bool
	lastRound              int32
	yield                  func(bool) bool
	output                 *os.File
	hidden                 bool
	players, repeat, frame int
	keys                   [2]InputBits
	mixer                  *Normalizer
	audio                  [1600]int16 // trailing 133 ms at 12 kHz
	playback               chan [chunk][2]float64
	pixels                 []byte
}

var arena = &arenaWorker{}
var sharedWindow *Window
var arenaTasks = make(chan func(), 65536)

// iter.Pull switches only at the input barrier, on the locked OpenGL thread.
// Each match retains its own Lua stack, System, RNG, commands, and audio mixer.
// The parent sends inputs in ascending lane order, skipping finished rounds.
func main() {
	processCommandLine()
	initArena()
	n, err := strconv.Atoi(sys.cmdFlags["-lanes"])
	if sys.cmdFlags["-lanes"] == "" {
		n, err = 1, nil
	}
	if err != nil || n < 1 || (n > 1 && !arena.hidden) {
		panic("invalid -lanes")
	}
	if n == 1 {
		runMatch()
		return
	}
	type slot struct {
		world    *System
		agent    *arenaWorker
		next     func() (bool, bool)
		finished bool
	}
	group := make([]slot, n)
	base, flags, seed := *arena, sys.cmdFlags, sys.randseed
	seeds := strings.Split(flags["-arena-seeds"], ",")
	if seeds[0] != "" && len(seeds) != n {
		panic("expected one seed per lane")
	}
	for i := range group {
		g := &group[i]
		g.world = arenaSystem()
		g.world.cmdFlags = flags
		g.world.randseed = seed
		if seeds[0] != "" {
			v, err := strconv.ParseInt(seeds[i], 10, 32)
			if err != nil || v < 1 {
				panic("invalid lane seed")
			}
			g.world.randseed = int32(v)
		}
		a := base
		a.lane = i
		g.agent = &a
		g.next, _ = iter.Pull(func(yield func(bool) bool) {
			arena.yield = yield
			runMatch()
		})
	}
	for {
		complete := true
		for i := range group {
			g := &group[i]
			if g.finished {
				continue
			}
			sys, arena = g.world, g.agent
			var ok bool
			g.finished, ok = g.next()
			if !ok {
				return
			}
			if !g.finished {
				complete = false
			}
		}
		if complete {
			for i := range group {
				group[i].finished = false
			}
		}
	}
}

func initArena() {
	if os.Getenv("IK_ARENA") != "1" || sys.cmdFlags["-config"] == "" || sys.cmdFlags["-p2"] == "" {
		panic("Launch through arena.py with a private config")
	}
	arena.output, os.Stdout = os.Stdout, os.Stderr
	read := func(name string) int {
		n, err := strconv.Atoi(sys.cmdFlags[name])
		if err != nil || n < 1 {
			panic("invalid " + name)
		}
		return n
	}
	arena.players, arena.repeat = read("-agents"), read("-repeat")
	_, arena.hidden = sys.cmdFlags["-hidden"]
	_, arena.audit = sys.cmdFlags["-arena-audit"]
	rounds, _ := strconv.Atoi(sys.cmdFlags["-rounds"])
	arena.multi = rounds > 1
	Srand(int32(read("-seed")))
}

// IKQ1 ends a visible session without recording a winner. Only send it
// immediately after polling the window, never from general shutdown or EOF.
func (a *arenaWorker) quit(closed bool) {
	var packet [32]byte
	copy(packet[:], "IKQ1")
	packet[4] = 1 // Escape
	if closed {
		packet[4] = 2 // window close
	}
	fmt.Fprintln(os.Stderr, "ARENA_QUIT", packet[4])
	_, err := a.output.Write(packet[:])
	chk(err)
	os.Exit(0)
}

// Drive the game mixer by simulation time on both backends. Wall-clock playback
// consumes a copy so neither a slow speaker nor offscreen rendering alters input.
func (a *arenaWorker) initAudio(s *System) {
	a.mixer = NewNormalizer(s.soundMixer)
	if a.hidden {
		return
	}
	if err := speaker.Init(audioFrequency, audioOutLen); err != nil {
		fmt.Fprintln(os.Stderr, "Playback unavailable:", err)
		return
	}
	a.playback = make(chan [chunk][2]float64, 5)
	speaker.Play(&arenaSpeaker{queue: a.playback})
}

type arenaSpeaker struct {
	queue   chan [chunk][2]float64
	pending [][2]float64
}

func (p *arenaSpeaker) Err() error { return nil }
func (p *arenaSpeaker) Stream(out [][2]float64) (int, bool) {
	n := len(out)
	for len(out) > 0 {
		if len(p.pending) == 0 {
			select {
			case next := <-p.queue:
				p.pending = next[:]
			default:
				for i := range out {
					out[i] = [2]float64{}
				}
				return n, true
			}
		}
		used := copy(out, p.pending)
		p.pending = p.pending[used:]
		out = out[used:]
	}
	return n, true
}

func (a *arenaWorker) mix() {
	var buf [chunk][2]float64
	a.mixer.Stream(buf[:])
	if a.playback != nil {
		select {
		case a.playback <- buf:
		default:
		}
	}
	offset := copy(a.audio[:], a.audio[chunk/4:])
	for i := 0; i < chunk; i += 4 {
		sum := 0.0
		for _, s := range buf[i : i+4] {
			sum += s[0] + s[1]
		}
		a.audio[offset+i/4] = int16(math.Max(-1, math.Min(1, sum/8)) * 32767)
	}
}

func (a *arenaWorker) needsFrame(s *System) bool {
	return s.intro == 0 && s.finish == FT_NotYet && a.frame%a.repeat == 0
}

// Diagnostics go to a separate log, never to the policy observation pipe.
func (a *arenaWorker) report(s *System, event string) {
	if !a.audit {
		return
	}
	players := make([]map[string]interface{}, 2)
	for i := range players {
		c := s.chars[i][0]
		players[i] = map[string]interface{}{"pal": c.palno(), "ai": c.aiLevel(), "life": c.life, "max": c.lifeMax, "vars": c.ivar[:60]}
	}
	data, err := json.Marshal(map[string]interface{}{"lane": a.lane, "event": event, "round": s.round, "frames": a.frame, "winner": s.winTeam + 1, "finish": s.finish, "time": s.time, "wins": s.wins, "players": players})
	chk(err)
	fmt.Fprintln(os.Stderr, "ARENA_AUDIT", string(data))
}

func (a *arenaWorker) advance(s *System) bool {
	a.mix()
	if s.intro == 0 && s.finish == FT_NotYet && s.round != a.lastRound {
		a.lastRound = s.round
		a.ended = false
		a.report(s, "start")
	}
	if s.finish != FT_NotYet && !a.ended {
		a.report(s, "finish")
		a.ended = true
		if a.multi {
			a.keys = [2]InputBits{}
		}
	}
	done := s.finish != FT_NotYet && (a.hidden || s.roundOver())
	if a.multi {
		done = s.finish != FT_NotYet && s.roundOver() && s.matchOver()
	}
	if !done && !a.needsFrame(s) {
		if s.intro == 0 && s.finish == FT_NotYet {
			a.frame++
		}
		return false
	}
	w, h := s.scrrect[2], s.scrrect[3]
	life := func(c *Char) int32 { return int32(1e6 * float64(c.life) / float64(c.lifeMax)) }
	header := [7]int32{0, int32(a.frame), w, h, life(s.chars[0][0]), life(s.chars[1][0]), 0}
	if done {
		header[0], header[6] = 1, int32(s.winTeam+1)
		if a.multi {
			header[6] = 0
			if s.wins[0] > s.wins[1] {
				header[6] = 1
			} else if s.wins[1] > s.wins[0] {
				header[6] = 2
			}
		}
		a.report(s, "end")
	}
	if a.yield != nil {
		chk(binary.Write(a.output, binary.LittleEndian, int32(a.lane)))
	}
	_, err := a.output.WriteString("IKA1")
	chk(err)
	chk(binary.Write(a.output, binary.LittleEndian, header))
	if done {
		if a.yield != nil {
			a.yield(true)
		}
		return true
	}
	if len(a.pixels) != int(w*h*4) {
		a.pixels = make([]byte, w*h*4)
	}
	gfx.ReadPixels(a.pixels, int(w), int(h))
	_, err = a.output.Write(a.pixels)
	chk(err)
	chk(binary.Write(a.output, binary.LittleEndian, &a.audio))
	if a.yield != nil {
		a.yield(false)
		gfx.BeginFrame(true)
	}
	var keys [2]uint16
	chk(binary.Read(os.Stdin, binary.LittleEndian, &keys))
	for i, b := range keys {
		a.keys[i] = InputBits(b)
	}
	a.frame++
	return false
}

// Hidden workers wait for a new seed at the end of a round. Reuse loaded
// assets, but restore the initial round snapshot with Ikemen's F4 reset.
func (a *arenaWorker) restart(s *System) bool {
	if !a.hidden {
		return false
	}
	var seed int32
	if binary.Read(os.Stdin, binary.LittleEndian, &seed) != nil || seed == 0 {
		return false
	}
	Srand(seed)
	a.keys = [2]InputBits{}
	a.frame = 0
	a.lastRound = 0
	a.ended = false
	a.audio = [1600]int16{}
	s.clearAllSound()
	s.soundMixer.Clear()
	a.mixer = NewNormalizer(s.soundMixer)
	s.gameTime, s.paused, s.accel = 0, false, 1
	s.aiInput = [len(s.aiInput)]AiInput{}
	s.roundResetFlg = true
	s.frameSkip = false
	s.stage.reset()
	return true
}
