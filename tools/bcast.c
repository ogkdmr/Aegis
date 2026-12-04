#define _GNU_SOURCE  /* posix_spawn_file_actions_addfchdir_np (glibc 2.29+) */
#include <sys/stat.h>
#include <sys/wait.h>
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <spawn.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>
#include <unistd.h>
#include <mpi.h>

extern char **environ;

#define CHECK_ERROR(cond, errstr)               \
    do {                                        \
        if (cond) {                             \
            perror(errstr);                     \
            MPI_Abort(MPI_COMM_WORLD, 1);       \
        }                                       \
    } while (0)

#define BUFFER_SIZE (1L << 30) // 1GB Chunks

static double get_elapsed(struct timespec t1, struct timespec t2);

/* Any non-zero tar exit fails the copy. Exit 1 is not harmless: on create
 * it means a file changed while it was read, and tar pads the shortfall
 * with zeros, so the staged copy would be silently corrupt. */
static int tar_failed(int status)
{
    return status == -1 || !WIFEXITED(status) || WEXITSTATUS(status) != 0;
}

/* Start argv (looked up on PATH, no shell, so paths need no quoting) with its
 * stdout (to_child == 0) or stdin (to_child == 1) on a pipe, and return our
 * end of the pipe. If cwd_fd >= 0, the child starts in that directory.
 * posix_spawn avoids fork(), which is unsafe with the NIC memory
 * registrations of an initialized MPI process. */
static FILE *spawn(char *const argv[], int to_child, pid_t *pid, int cwd_fd)
{
    int fds[2];
    if (pipe(fds) != 0) return NULL;
    int target = to_child ? STDIN_FILENO : STDOUT_FILENO;
    int theirs = to_child ? fds[0] : fds[1];
    int ours = to_child ? fds[1] : fds[0];

    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, theirs, target);
    if (theirs != target) posix_spawn_file_actions_addclose(&actions, theirs);
    posix_spawn_file_actions_addclose(&actions, ours);
    if (cwd_fd >= 0) posix_spawn_file_actions_addfchdir_np(&actions, cwd_fd);
    int rc = posix_spawnp(pid, argv[0], &actions, NULL, argv, environ);
    posix_spawn_file_actions_destroy(&actions);
    close(theirs);
    if (rc != 0) {
        close(ours);
        errno = rc;
        return NULL;
    }
    fcntl(ours, F_SETFD, FD_CLOEXEC); /* later children must not inherit it */
    return fdopen(ours, to_child ? "w" : "r");
}

/* Close our end of a spawned child's pipe and return its wait status. */
static int finish(FILE *stream, pid_t pid)
{
    int status;
    fclose(stream);
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) return -1;
    }
    return status;
}

/* Open a directory, refusing a symlink (O_NOFOLLOW) or anything else, or abort. */
static int open_dir_nofollow(const char *dir)
{
    int fd = open(dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        struct stat st;
        if (lstat(dir, &st) == 0 && S_ISLNK(st.st_mode))
            fprintf(stderr, "bcast: %s is a symlink: refusing to stage through it\n", dir);
        else
            perror(dir);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return fd;
}

/* mkdir -p, the last directory with mode (the umask applies) */
static int make_dirs(const char *path, mode_t mode)
{
    char *dir = strdup(path);
    int rc = 0;
    for (char *p = dir + 1; *p && rc == 0; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(dir, 0777) != 0 && errno != EEXIST) rc = -1;
            *p = '/';
        }
    }
    if (rc == 0 && mkdir(dir, mode) != 0 && errno != EEXIST) rc = -1;
    free(dir);
    return rc;
}

int main(int argc, char **argv) {
    struct timespec start, end;
    const char *destdir;
    int rank;
    unsigned long long total_bytes = 0;
    int no_root_write = 0;
    int dereference = 0;
    int dest_mode = -1;  /* --mode, or -1 (none) or -2 (invalid) */
    mode_t mask = umask(0);  /* read before MPI_Init can start threads */
    umask(mask);

    clock_gettime(CLOCK_MONOTONIC, &start);

    /* Parse args BEFORE MPI_Init — some implementations rewrite argv. */
    int positional[2];
    int npos = 0;
    char *files_from = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--no-root-write") == 0) {
            no_root_write = 1;
        } else if (strcmp(argv[i], "--dereference") == 0) {
            dereference = 1;
        } else if (strcmp(argv[i], "--files-from") == 0 && i + 1 < argc) {
            files_from = strdup(argv[++i]);
        } else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            char *end;
            const char *arg = argv[++i];
            long mode = strtol(arg, &end, 8);
            dest_mode = (*arg && !*end && mode >= 0 && mode <= 0777) ? (int)mode : -2;
        } else {
            if (npos < 2) positional[npos] = i;
            npos++;
        }
    }

    /* Copy positional args into local strings so we no longer depend on argv. */
    char *srcpath = (npos >= 1) ? strdup(argv[positional[0]]) : NULL;
    char *destpath = (npos >= 2) ? strdup(argv[positional[1]]) : strdup("/tmp");
    destdir = destpath;

    MPI_Init(NULL, NULL);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    if (npos < 1 || dest_mode == -2) {
        if (rank == 0) {
            fprintf(stderr, "Usage: bcast [--no-root-write] [--dereference] [--mode OCTAL] [--files-from LIST] <src> [dest]\n"
                            "  Copies <src> into <dest> on every rank. With --files-from, copies\n"
                            "  only the entries named in LIST (NUL-terminated paths relative to\n"
                            "  <src>) into <dest>. --dereference copies what symlinks point to.\n"
                            "  --mode gives <dest> those permissions less the umask, created or\n"
                            "  existing, as tar gives a directory it extracts; <dest> must not\n"
                            "  be a symlink.\n");
        }
        MPI_Finalize();
        return 1;
    }

    FILE *archive = NULL;
    pid_t archive_pid = 0;

    // --- RANK 0: OPEN READ STREAM ---
    if (rank == 0) {
        // Strip trailing slash to safely handle directories
        int last_idx = strlen(srcpath) - 1;
        if (last_idx > 0 && srcpath[last_idx] == '/') srcpath[last_idx] = '\0';

        char *dup = strdup(srcpath);
        char *tar_argv[12];
        int n = 0;
        tar_argv[n++] = "tar";
        if (dereference) tar_argv[n++] = "--dereference";
        if (files_from) {
            // Only the listed entries, relative to srcpath
            char *rest[] = {"-C", srcpath, "-cf", "-", "--null", "--verbatim-files-from",
                            "-T", files_from, NULL};
            for (char **arg = rest; *arg; arg++) tar_argv[n++] = *arg;
            tar_argv[n] = NULL;
            archive = spawn(tar_argv, 0, &archive_pid, -1);
        } else {
            char *slash = strrchr(dup, '/');
            char *left, *right;

            if (slash != NULL) {
                *slash = '\0';
                left = (slash == dup) ? "/" : dup;
                right = slash + 1;
            } else {
                left = ".";
                right = dup;
                // Use cwd as base if no path provided
            }

            char *rest[] = {"-C", left, "-cf", "-", "--", right, NULL};
            for (char **arg = rest; *arg; arg++) tar_argv[n++] = *arg;
            tar_argv[n] = NULL;
            archive = spawn(tar_argv, 0, &archive_pid, -1);
        }
        CHECK_ERROR(!archive, "spawning tar (read)");
        free(dup);

        printf("bcast: Broadcasting %s to %s ()...\n", srcpath, destdir);
    }

    // --- OPEN WRITE STREAM (skip on rank 0 when --no-root-write) ---
    int skip_write = (rank == 0 && no_root_write);
    FILE *dest = NULL;
    pid_t dest_pid = 0;

    if (!skip_write) {
        CHECK_ERROR(make_dirs(destdir, dest_mode < 0 ? 0777 : (mode_t)dest_mode) != 0, destdir);
        char *untar_into[] = {"tar", "-xf", "-", "-C", (char *)destdir, NULL};
        char *untar_here[] = {"tar", "-xf", "-", NULL};
        int dir_fd = -1;
        if (dest_mode >= 0) {
            /* A listed copy's archive holds the entries, not <dest> itself, so
             * <dest> is the staged dir: refuse a symlink there, set its mode
             * through the open dir (an existing dir too, as tar overwrites it),
             * and start tar in that very dir, so that replacing the path later
             * cannot redirect either. Its parents are trusted, as before. */
            dir_fd = open_dir_nofollow(destdir);
            CHECK_ERROR(fchmod(dir_fd, (mode_t)dest_mode & ~mask) != 0, destdir);
        }
        dest = spawn(dir_fd >= 0 ? untar_here : untar_into, 1, &dest_pid, dir_fd);
        CHECK_ERROR(!dest, "spawning tar (write)");
        if (dir_fd >= 0) close(dir_fd);
    }

    // --- STREAMING LOOP ---
    void *buf = malloc(BUFFER_SIZE);
    assert(buf);

    while (1) {
        int chunk_size = 0;

        // Rank 0: Read until BUFFER_SIZE is full or EOF
        if (rank == 0) {
            size_t bytes_read = 0;
            while (bytes_read < BUFFER_SIZE) {
                // Try to read the remaining space in the buffer
                size_t n = fread((char*)buf + bytes_read, 1, BUFFER_SIZE - bytes_read, archive);

                if (n == 0) { // EOF or Error
                    if (ferror(archive)) {
                         perror("fread error");
                         MPI_Abort(MPI_COMM_WORLD, 1);
                    }
                    break;
                }
                bytes_read += n;
            }
            chunk_size = bytes_read;
        }

        // 1. Broadcast how much data is in this chunk (0 means Done)
        MPI_Bcast(&chunk_size, 1, MPI_INT, 0, MPI_COMM_WORLD);

        if (chunk_size == 0) {
            break;
        }

        // 2. Broadcast the actual data
        MPI_Bcast(buf, chunk_size, MPI_BYTE, 0, MPI_COMM_WORLD);

        // 3. Write to local SSD (Handle partial writes if necessary, though uncommon on local disk)
        if (!skip_write) {
            size_t total_written = 0;
            while (total_written < chunk_size) {
                size_t n = fwrite((char*)buf + total_written, 1, chunk_size - total_written, dest);
                if (n == 0) {
                     fprintf(stderr, "Rank %d: Write error (Disk full?)\n", rank);
                     MPI_Abort(MPI_COMM_WORLD, 1);
                }
                total_written += n;
            }
        }

        total_bytes += chunk_size;
    }

    if (rank == 0 && tar_failed(finish(archive, archive_pid))) {
        fprintf(stderr, "bcast: reading %s failed (tar error)\n", srcpath);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if (dest && tar_failed(finish(dest, dest_pid))) {
        fprintf(stderr, "Rank %d: extracting into %s failed (tar error)\n", rank, destdir);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    free(buf);
    free(srcpath);
    free(destpath);
    free(files_from);

    // --- TIMING ---
    clock_gettime(CLOCK_MONOTONIC, &end);
    double elapsed = get_elapsed(start, end);
    double max_time;
    MPI_Reduce(&elapsed, &max_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double gb = (double)total_bytes / (1024.0 * 1024.0 * 1024.0);
        printf("bcast: Transferred %.2f GiB in %.2f seconds (%.2f GiB/s)\n",
            gb, max_time, gb/max_time);
    }

    MPI_Finalize();
    return 0;
}

static double get_elapsed(struct timespec t1, struct timespec t2)
{
    time_t sec = t2.tv_sec - t1.tv_sec;
    long nsec = t2.tv_nsec - t1.tv_nsec;
    if (nsec < 0) { sec--; nsec += 1000000000L; }
    return sec + nsec * 1e-9;
}
