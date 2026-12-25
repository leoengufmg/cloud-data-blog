A streaming pipeline never gets to see "the end" of its data. So how does it know when a 5-minute window is finished?

Day 10 of my 30-day series on the GCP Professional Data Engineer certification: streaming with Dataflow.

→ Aggregate by event time, not processing time. A burst of buffered events otherwise shows up as a spike that never happened
→ Fixed, sliding and session windows answer different questions: "every 5 minutes", "rolling hour" and "until the user goes quiet"
→ The watermark is Dataflow's estimate of completeness. Triggers decide when to emit: early previews, the on-time result, late corrections
→ Late data is dropped by default. Allowed lateness keeps windows open longer, at the cost of more state
→ For BigQuery, the Storage Write API is the default for new streaming pipelines, and keeping raw events lets a nightly batch job rebuild exact totals

The article follows a fictional bike-sharing operator in Santiago whose docks sometimes go offline for an hour, and how its live dashboard and finance totals both stay correct.

How late does data get in your streaming pipelines, and how do you handle it?

https://leoengufmg.github.io/cloud-data-blog/gcp-pde-30-days/

#DataEngineering #GoogleCloud #Dataflow #ApacheBeam #Streaming
