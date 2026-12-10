# OhMyThreads.jl: the blocks of the parallel axes of a Threaded executor as tasks
module TomographOhMyThreadsExt

using Tomograph, OhMyThreads
using Tomograph: Threaded, Worker, Context

function Tomograph.threadedforeach(f, ex::Threaded, jobs, ctx::Context)
  # all tasks share the context; the flag skips the remaining jobs after the first error
  w = Worker(1, ctx)
  failed = Threads.Atomic{Bool}(false)
  run(job) =
    failed[] || try
      f(job, w)
    catch
      failed[] = true
      rethrow()
    end
  try
    if ex.scheduler === nothing
      tforeach(run, jobs)
    else
      tforeach(run, jobs; scheduler=ex.scheduler)
    end
  catch err
    Tomograph.throwfirst(err)
  end
  nothing
end

end
